#!/usr/bin/env python3
import time
import threading
import queue
import glob
import os
import csv
import atexit
from datetime import datetime
from collections import deque
import re
import pyvisa
from pyvisa import VisaIOError
import matplotlib.pyplot as plt
import sys

# ------------------ USER CONFIG ------------------
TEMPERATURE_K       = 295
INITIAL_TARGET_V_CH1 = 0.0       # first target for CH1; change interactively
INITIAL_TARGET_V_CH2 = 0.0       # first target for CH2; change interactively
SLEW_RATE_V_PER_MIN = 1.0         # V/min
CHANNEL_MODE        = 'CH1+CH2'   # 'CH1', 'CH2', or 'CH1+CH2'
RP100_ADDR          = 'ASRL/dev/cu.usbmodem1401::INSTR'      # 'auto' or 'ASRL/dev/cu.usbmodem1234::INSTR'
USE_PYVISA_PY       = True

UPDATE_INTERVAL     = 0.2         # s (measurement cadence)
PLOT_WINDOW_SEC     = 600         # s shown on x-axis
PLOT_FPS            = 1           # Hz (reduce load for long runs)

# --- Logging options ---up 
LOG_DIR               = "./logs"
LOG_FLUSH_EVERY_N     = 25        # flush every N samples
INCLUDE_EVENTS_IN_CSV = True      # write command/status events as comment lines
# -------------------------------------------------

# -------- Safety window from temperature ----------
if TEMPERATURE_K > 100:
    v_max = 120
else:
    v_max = (-4/5)*TEMPERATURE_K + 200
if TEMPERATURE_K > 225:
    v_min = -20
else:
    v_min = (4/5)*TEMPERATURE_K - 200

def assert_safe(v: float):
    if not (v_min <= v <= v_max):
        raise ValueError(f"Requested {v:.3f} V is outside safe [{v_min:.1f}, {v_max:.1f}] V at {TEMPERATURE_K} K")

# -------------- VISA / PSU helpers ----------------
def list_serial_candidates():
    cands = []
    for pat in ("/dev/cu.usbmodem*", "/dev/tty.usbmodem*",
                "/dev/cu.usbserial*", "/dev/tty.usbserial*"):
        cands.extend(glob.glob(pat))
    return sorted(cands)

def open_rp100(resource_or_auto='auto'):
    """
    Крос-платформне відкриття RP100:
    - Якщо передано COM-рядок (напр. 'COM5'), конвертуємо його в 'ASRL5::INSTR'.
    - Якщо передано вже VISA-ідентифікатор (напр. 'ASRL5::INSTR' або 'ASRL/dev/cu.usbmodem123::INSTR'), відкриваємо напряму.
    - Якщо 'auto', шукаємо послідовні ресурси через rm.list_resources() (ASRL...), а на Unix ще й підтягуємо /dev/... кандидати.
    """
    rm = pyvisa.ResourceManager('@py' if USE_PYVISA_PY else None)

    # Явно заданий ресурс
    if resource_or_auto != 'auto':
        res = resource_or_auto
        # Підтримка короткого формату 'COMx'
        m = re.fullmatch(r'COM(\d+)', str(res), flags=re.IGNORECASE)
        if m:
            res = f"ASRL{m.group(1)}::INSTR"
        inst = rm.open_resource(res)
        _configure_serial(inst)
        return rm, inst

    # AUTO: спершу пробуємо знайти ASRL ресурси через VISA
    candidates = [r for r in rm.list_resources() if r.upper().startswith('ASRL')]

    # Якщо нічого не знайшли і це не Windows — додаємо /dev/* як у твоїй логіці
    if not candidates and os.name != 'nt':
        for dev in list_serial_candidates():
            # Зберігаємо початковий стиль: обгортка /dev/... у ASRL...::INSTR
            candidates.append(f"ASRL{dev}::INSTR")

    if not candidates:
        raise RuntimeError(
            "Не знайдено жодного послідовного VISA-ресурсу (ASRL...). "
            "Спробуй вказати RP100_ADDR='ASRL5::INSTR' (для COM5) або 'COM5'."
        )

    last_err = None
    for visa_name in candidates:
        try:
            inst = rm.open_resource(visa_name)
            _configure_serial(inst)
            print(f"[INFO] Connected via {visa_name}")
            return rm, inst
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Не вдалося відкрити жоден порт із {candidates}\nОстання помилка: {last_err}")

def _configure_serial(inst):
    inst.read_termination  = "\n"
    inst.write_termination = "\n"
    inst.timeout = 1000  # ms

def safe_write(cmd):
    try:
        psu.write(cmd)
        return True
    except (VisaIOError, OSError) as e:
        print(f"[WARN] write failed: {e} ({cmd})")
        return False

def set_slew(v_per_min: float):
    slew_per_sec = v_per_min / 60.0
    safe_write(f"SOUR1:VOLT:SLEW {slew_per_sec:.6f}")
    safe_write(f"SOUR2:VOLT:SLEW {slew_per_sec:.6f}")

def outputs_on():
    if 'CH1' in CHANNEL_MODE: safe_write("OUTP1 1")
    if 'CH2' in CHANNEL_MODE: safe_write("OUTP2 1")

def outputs_off():
    if 'CH1' in CHANNEL_MODE: safe_write("OUTP1 0")
    if 'CH2' in CHANNEL_MODE: safe_write("OUTP2 0")

def set_target(v_ch1=None, v_ch2=None):
    """Set target voltage for one or both channels independently"""
    if v_ch1 is not None and 'CH1' in CHANNEL_MODE:
        safe_write(f"SOUR1:VOLT {v_ch1:.6f}")
    if v_ch2 is not None and 'CH2' in CHANNEL_MODE:
        safe_write(f"SOUR2:VOLT {v_ch2:.6f}")

def try_measure():
    """Measure voltage from both channels if available"""
    result = {}
    try:
        if 'CH1' in CHANNEL_MODE:
            for cmd in ("MEAS1:VOLT?", "MEAS:VOLT?"):
                try:
                    result['CH1'] = float(psu.query(cmd).strip())
                    break
                except Exception:
                    pass
        if 'CH2' in CHANNEL_MODE:
            try:
                result['CH2'] = float(psu.query("MEAS2:VOLT?").strip())
            except Exception:
                pass
    except Exception:
        pass
    return result if result else None

# -------------- CSV LOGGER (non-daemon) --------------
class CsvLogger(threading.Thread):
    def __init__(self, log_dir, flush_every=25, include_events=True):
        super().__init__(daemon=False)  # non-daemon: we will join() on exit
        self.q = queue.Queue()
        self.flush_every = flush_every
        self.include_events = include_events
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"rp100_log_{ts}.csv")
        self._stop = threading.Event()
        self._stopping = False
        self._n_since_flush = 0
        self._file = open(self.path, "w", newline="")
        self._csv = csv.writer(self._file)
        # Header
        self._file.write("# RP100 log\n")
        self._file.write(f"# started_at,{datetime.now().isoformat()}\n")
        self._file.write(f"# temperature_K,{TEMPERATURE_K}\n")
        self._file.write(f"# safe_range_V,[{v_min:.1f},{v_max:.1f}]\n")
        self._csv.writerow(["unix_time_s","elapsed_s","voltage_V","target_V","slew_V_per_min"])

    def log_sample(self, unix_time, elapsed_s, voltage, target, slew):
        if not self._stopping:
            self.q.put(("sample", (unix_time, elapsed_s, voltage, target, slew)))

    def log_event(self, text):
        if self.include_events and not self._stopping:
            self.q.put(("event", text))

    def run(self):
        while not self._stop.is_set() or not self.q.empty():
            try:
                kind, payload = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if kind == "sample":
                self._csv.writerow(payload)
                self._n_since_flush += 1
                if self._n_since_flush >= self.flush_every:
                    self._file.flush()
                    os.fsync(self._file.fileno())
                    self._n_since_flush = 0
            elif kind == "event":
                self._file.write(f"# {datetime.now().isoformat()} | {payload}\n")
                self._file.flush()
                os.fsync(self._file.fileno())
        # final flush/close
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()

    def stop(self):
        # prevent any new enqueues, then signal run() to drain & exit
        self._stopping = True
        self._stop.set()

# atexit failsafe (no prints here; stdout may be closing)
_logger_instance = None
def _clean_shutdown():
    try:
        if _logger_instance is not None:
            _logger_instance.stop()
            _logger_instance.join()
    except Exception:
        pass
atexit.register(_clean_shutdown)

# -------------- Input thread (daemon) ----------------
cmd_q = queue.Queue()

def print_help():
    print(
        "\nCommands:\n"
        "  up <V1> [V2]     : ramp UP channel(s) to V1 (and V2 if provided)\n"
        "                     Examples: 'up 100' (CH1 only), 'up 100 -10' (CH1=100, CH2=-10)\n"
        "  set <V1> [V2]    : same as 'up'\n"
        "  down <V1> [V2]   : ramp DOWN channel(s) to V1 (and V2 if provided)\n"
        "                     Examples: 'down 0' (CH1 only), 'down 0 100' (CH1=0, CH2=100)\n"
        "  rate <Vmin>      : set slew rate in V/min\n"
        "  on <1|2>         : enable output for channel 1 or 2 (e.g., 'on 1')\n"
        "  off <1|2>        : disable output for channel 1 or 2 (e.g., 'off 1')\n"
        "  on               : enable all outputs\n"
        "  off              : disable all outputs\n"
        "  status           : show current/target/slew/safe range\n"
        "  ports            : list detected serial ports\n"
        "  quit             : exit program (outputs remain ON)\n"
        "  help             : show this help\n"
    )
        
def input_thread():
    print_help()
    while True:
        try:
            # Avoid builtin input() in background thread on macOS (MacOSX backend)
            print("> ", end="", flush=True)
            s = sys.stdin.readline()
            if not s:
                break  # EOF
            s = s.strip()
        except Exception:
            break
        cmd_q.put(s)

inp_thr = threading.Thread(target=input_thread, daemon=True)

# -------------- Plot setup ----------------
plt.ion()
fig, ax = plt.subplots()
line_ch1, = ax.plot([], [], '-', label='CH1', color='blue', linewidth=2)
line_ch2, = ax.plot([], [], '-', label='CH2', color='red', linewidth=2)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Voltage (V)")
ax.set_ylim(v_min - 5, max(10, v_max + 5))
ax.legend()
ax.grid(True, alpha=0.3)
plt.title(f"Live Voltage Control (Safe [{v_min:.1f},{v_max:.1f}] V @ {TEMPERATURE_K} K)")

SAMPLE_RATE = 1.0 / UPDATE_INTERVAL
MAXLEN = int(SAMPLE_RATE * (PLOT_WINDOW_SEC + 30))
times = deque(maxlen=MAXLEN)
vals_ch1 = deque(maxlen=MAXLEN)
vals_ch2 = deque(maxlen=MAXLEN)

# -------------- Background measurement thread --------------
_measure_lock  = threading.Lock()
_measure_cache = {"result": None}

def _measurement_worker():
    while True:
        r = try_measure()
        with _measure_lock:
            _measure_cache["result"] = r
        time.sleep(UPDATE_INTERVAL)

_meas_thr = threading.Thread(target=_measurement_worker, daemon=True)

# -------------- Main state --------------
slew_v_per_min = SLEW_RATE_V_PER_MIN
slew_v_per_sec = slew_v_per_min / 60.0
current_target_ch1 = INITIAL_TARGET_V_CH1
current_target_ch2 = INITIAL_TARGET_V_CH2
estimate_v_ch1 = 0.0
estimate_v_ch2 = 0.0

# -------------- Init instrument + logger --------------
assert_safe(INITIAL_TARGET_V_CH1)
assert_safe(INITIAL_TARGET_V_CH2)
rm, psu = open_rp100(RP100_ADDR)
set_slew(slew_v_per_min)
outputs_on()
set_target(INITIAL_TARGET_V_CH1, INITIAL_TARGET_V_CH2)
current_target = (INITIAL_TARGET_V_CH1, INITIAL_TARGET_V_CH2)
start_time = time.monotonic()
print(f"[INFO] Outputs ON. Slew = {slew_v_per_min:.3f} V/min. Initial targets = CH1: {INITIAL_TARGET_V_CH1:.3f} V, CH2: {INITIAL_TARGET_V_CH2:.3f} V")

logger = CsvLogger(LOG_DIR, flush_every=LOG_FLUSH_EVERY_N, include_events=INCLUDE_EVENTS_IN_CSV)
_logger_instance = logger  # for atexit fallback
logger.start()
logger.log_event(f"startup: slew={slew_v_per_min:.3f} V/min, initial_targets=CH1: {INITIAL_TARGET_V_CH1:.3f} V, CH2: {INITIAL_TARGET_V_CH2:.3f} V, channel_mode={CHANNEL_MODE}")

inp_thr.start()
_meas_thr.start()

try:
    next_plot = time.monotonic()
    while True:
        loop_start = time.monotonic()
        dt = UPDATE_INTERVAL

        with _measure_lock:
            measured = _measure_cache["result"]

        # Update estimates for each channel
        if measured is not None:
            if 'CH1' in measured:
                estimate_v_ch1 = measured['CH1']
            if 'CH2' in measured:
                estimate_v_ch2 = measured['CH2']
        else:
            # Estimate based on slew rate
            dv_ch1 = current_target_ch1 - estimate_v_ch1
            step_ch1 = max(-slew_v_per_sec*dt, min(slew_v_per_sec*dt, dv_ch1))
            estimate_v_ch1 += step_ch1
            
            dv_ch2 = current_target_ch2 - estimate_v_ch2
            step_ch2 = max(-slew_v_per_sec*dt, min(slew_v_per_sec*dt, dv_ch2))
            estimate_v_ch2 += step_ch2

        # Use CH1 for primary plotting (or average both if in dual mode)
        if CHANNEL_MODE == 'CH1+CH2':
            v_actual = (estimate_v_ch1 + estimate_v_ch2) / 2.0
        elif 'CH1' in CHANNEL_MODE:
            v_actual = estimate_v_ch1
        else:
            v_actual = estimate_v_ch2

        t_elapsed = loop_start - start_time
        times.append(t_elapsed)
        vals_ch1.append(estimate_v_ch1)
        vals_ch2.append(estimate_v_ch2)

        # --- Log the sample ---
        avg_target = (current_target_ch1 + current_target_ch2) / 2.0 if CHANNEL_MODE == 'CH1+CH2' else (current_target_ch1 if 'CH1' in CHANNEL_MODE else current_target_ch2)
        logger.log_sample(time.time(), t_elapsed, v_actual, avg_target, slew_v_per_min)

        # --- Plot (throttled) ---
        now = time.monotonic()
        if now >= next_plot:
            ax.set_xlim(max(0, t_elapsed - PLOT_WINDOW_SEC), t_elapsed + 5)
            line_ch1.set_data(times, vals_ch1)
            line_ch2.set_data(times, vals_ch2)
            plt.draw()
            plt.pause(0.001)
            next_plot = now + (1.0 / PLOT_FPS)

        # --- Commands ---
        while not cmd_q.empty():
            raw = cmd_q.get().strip()
            if not raw:
                continue
            parts = raw.split()
            cmd   = parts[0].lower()

            def parse_values():
                """Parse one or two voltage values from command"""
                if len(parts) < 2:
                    return None, None
                try:
                    v1 = float(parts[1])
                    # If second value provided, parse it; otherwise return None for v2
                    v2 = float(parts[2]) if len(parts) > 2 else None
                    return v1, v2
                except (ValueError, IndexError):
                    return None, None

            if cmd in ("help", "?"):
                print_help()
                logger.log_event("help")

            elif cmd == "ports":
                cands = list_serial_candidates()
                if cands:
                    print("Serial candidates:")
                    for c in cands: print("  ", c)
                else:
                    print("No serial candidates found.")
                logger.log_event("ports")

            elif cmd in ("up", "set"):
                v1, v2 = parse_values()
                if v1 is None:
                    print("Value missing.")
                    continue
                
                # Safety checks
                assert_safe(v1)
                if v2 is not None and v2 != v1:
                    assert_safe(v2)
                
                # Check if it's actually going up
                if CHANNEL_MODE == 'CH1+CH2':
                    if v1 < estimate_v_ch1 - 1e-6:
                        print(f"Refusing CH1 decrease to {v1:.3f} V (current: {estimate_v_ch1:.3f} V). Use 'down'.")
                        logger.log_event(f"refused_up: CH1 from={estimate_v_ch1:.3f} to={v1:.3f}")
                        continue
                    if v2 is not None and v2 < estimate_v_ch2 - 1e-6:
                        print(f"Refusing CH2 decrease to {v2:.3f} V (current: {estimate_v_ch2:.3f} V). Use 'down'.")
                        logger.log_event(f"refused_up: CH2 from={estimate_v_ch2:.3f} to={v2:.3f}")
                        continue
                    current_target_ch1 = v1
                    current_target_ch2 = v2 if v2 is not None else v1
                    set_target(v1, current_target_ch2)
                    print(f"Ramping UP: CH1 → {v1:.3f} V, CH2 → {current_target_ch2:.3f} V")
                    logger.log_event(f"up: CH1={v1:.3f}, CH2={current_target_ch2:.3f}")
                elif 'CH1' in CHANNEL_MODE:
                    if v1 < estimate_v_ch1 - 1e-6:
                        print(f"Refusing decrease to {v1:.3f} V. Use 'down'.")
                        logger.log_event(f"refused_up: from={estimate_v_ch1:.3f} to={v1:.3f}")
                        continue
                    current_target_ch1 = v1
                    set_target(v_ch1=v1)
                    print(f"Ramping UP CH1 → {v1:.3f} V")
                    logger.log_event(f"up: CH1={v1:.3f}")
                else:
                    if v1 < estimate_v_ch2 - 1e-6:
                        print(f"Refusing decrease to {v1:.3f} V. Use 'down'.")
                        logger.log_event(f"refused_up: from={estimate_v_ch2:.3f} to={v1:.3f}")
                        continue
                    current_target_ch2 = v1
                    set_target(v_ch2=v1)
                    print(f"Ramping UP CH2 → {v1:.3f} V")
                    logger.log_event(f"up: CH2={v1:.3f}")

            elif cmd == "down":
                v1, v2 = parse_values()
                if v1 is None:
                    print("Value missing.")
                    continue
                
                # Safety checks
                assert_safe(v1)
                if v2 is not None and v2 != v1:
                    assert_safe(v2)
                
                if CHANNEL_MODE == 'CH1+CH2':
                    current_target_ch1 = v1
                    current_target_ch2 = v2 if v2 is not None else v1
                    set_target(v1, current_target_ch2)
                    print(f"Ramping DOWN: CH1 → {v1:.3f} V, CH2 → {current_target_ch2:.3f} V")
                    logger.log_event(f"down: CH1={v1:.3f}, CH2={current_target_ch2:.3f}")
                elif 'CH1' in CHANNEL_MODE:
                    current_target_ch1 = v1
                    set_target(v_ch1=v1)
                    print(f"Ramping DOWN CH1 → {v1:.3f} V")
                    logger.log_event(f"down: CH1={v1:.3f}")
                else:
                    current_target_ch2 = v1
                    set_target(v_ch2=v1)
                    print(f"Ramping DOWN CH2 → {v1:.3f} V")
                    logger.log_event(f"down: CH2={v1:.3f}")

            elif cmd == "rate":
                if len(parts) < 2:
                    print("Value missing.")
                    continue
                try:
                    vmin = float(parts[1])
                except ValueError:
                    print("Invalid value.")
                    continue
                if vmin <= 0:
                    print("Slew must be positive.")
                    continue
                slew_v_per_min = vmin
                slew_v_per_sec = slew_v_per_min / 60.0
                set_slew(slew_v_per_min)
                print(f"Slew updated: {slew_v_per_min:.3f} V/min.")
                logger.log_event(f"rate: slew={slew_v_per_min:.3f}")

            elif cmd == "status":
                if CHANNEL_MODE == 'CH1+CH2':
                    print(f"Status: CH1: {estimate_v_ch1:.3f} V → {current_target_ch1:.3f} V | "
                          f"CH2: {estimate_v_ch2:.3f} V → {current_target_ch2:.3f} V")
                    print(f"        Slew: {slew_v_per_min:.3f} V/min | Safe range: [{v_min:.1f}, {v_max:.1f}] V")
                elif 'CH1' in CHANNEL_MODE:
                    print(f"Status: CH1: {estimate_v_ch1:.3f} V → {current_target_ch1:.3f} V | "
                          f"Slew: {slew_v_per_min:.3f} V/min | Safe: [{v_min:.1f}, {v_max:.1f}] V")
                else:
                    print(f"Status: CH2: {estimate_v_ch2:.3f} V → {current_target_ch2:.3f} V | "
                          f"Slew: {slew_v_per_min:.3f} V/min | Safe: [{v_min:.1f}, {v_max:.1f}] V")
                logger.log_event("status")

            elif cmd == "off":
                # Check if a channel number is specified
                if len(parts) > 1:
                    try:
                        ch = int(parts[1])
                        if ch == 1:
                            safe_write("OUTP1 0")
                            print("CH1 output DISABLED.")
                            logger.log_event("output_off: CH1")
                        elif ch == 2:
                            safe_write("OUTP2 0")
                            print("CH2 output DISABLED.")
                            logger.log_event("output_off: CH2")
                        else:
                            print("Invalid channel. Use 1 or 2.")
                    except ValueError:
                        print("Invalid channel number.")
                else:
                    outputs_off()
                    print("All outputs DISABLED.")
                    logger.log_event("outputs_off")

            elif cmd == "on":
                # Check if a channel number is specified
                if len(parts) > 1:
                    try:
                        ch = int(parts[1])
                        if ch == 1:
                            safe_write("OUTP1 1")
                            print("CH1 output ENABLED.")
                            logger.log_event("output_on: CH1")
                        elif ch == 2:
                            safe_write("OUTP2 1")
                            print("CH2 output ENABLED.")
                            logger.log_event("output_on: CH2")
                        else:
                            print("Invalid channel. Use 1 or 2.")
                    except ValueError:
                        print("Invalid channel number.")
                else:
                    outputs_on()
                    print("All outputs ENABLED.")
                    logger.log_event("outputs_on")

            elif cmd == "quit":
                # Begin clean shutdown: avoid printing after logger join
                logger.log_event("quit")
                raise SystemExit

            else:
                print("Unknown command. Type 'help'.")
                logger.log_event(f"unknown_cmd: {raw}")

        # --- Pace the loop ---
        remaining = UPDATE_INTERVAL - (time.monotonic() - loop_start)
        if remaining > 0:
            time.sleep(remaining)

except SystemExit:
    pass
except KeyboardInterrupt:
    # Avoid extra prints after this point in case stdout is closing
    try: logger.log_event("keyboard_interrupt")
    except Exception: pass
except Exception as e:
    try: logger.log_event(f"error: {e}")
    except Exception: pass
finally:
    # Stop logger FIRST (no prints until it's joined)
    try:
        logger.stop()
        logger.join()   # wait fully to close file before _io teardown
    except Exception:
        pass

    # Now close instruments/GUI
    try: psu.close()
    except Exception: pass
    try: rm.close()
    except Exception: pass
    plt.ioff()
    plt.show()

    # It's safe to print again
    print(f"[INFO] CSV saved to: {logger.path}")