
import krpc
import time
import math
import csv
import os
import traceback
from datetime import datetime

# ====================================================
# НАСТРОЙКИ
# ====================================================

# Параметры взлёта
TARGET_AP = 100000
TARGET_PE = 75000

HEADING = 90
TURN_START = 1200
TURN_END = 48000
MAX_Q = 35000
BOOSTER_TIME = 65

# Орбитальный полёт
ORBIT_COUNT = 17
ATMOSPHERE = 70000

# Торможение
DEORBIT_PE = 25000
RETRO_ENGINE_NAME = "liquidenginemini.v2"

# Космонавт
EJECTION_ALT = 7000
MIN_EJECTION_ALT = 2800
MAX_EJECTION_SPEED = 200

# При какой высоте начинаем попытки
# раскрытия личного парашюта после EVA.
CHUTE_ALT = 6500

# Если аппарат уже на орбите,
# сразу испытывать возвращение.
RETURN_NOW_IF_ORBITING = True

# Испытательные режимы KSP.
# Используют отладочные возможности игры.
DEBUG_POWER = True
DEBUG_ATTITUDE = True

LOG_FILE = "vostok2_telemetry.csv"


# ====================================================
# ПОДКЛЮЧЕНИЕ
# ====================================================

print("Подключаемся к Kerbal Space Program...")

conn = krpc.connect(name="Vostok-2 Autopilot v12") # Соединение с игрой

sc = conn.space_center # Доступ к игровому миру
vessel = sc.active_vessel # Управляемый космический корабль

control = vessel.control # Управление кораблём
ap = vessel.auto_pilot # Управление ориентацией
orbit = vessel.orbit # Параметры орбиты
body = orbit.body # Параметры планеты

flight = vessel.flight(body.reference_frame) # Текущие параметры полёта
surface = flight

if body.name != "Kerbin":
    raise RuntimeError("Нужна планета Kerbin")

START_UT = sc.ut

phase = "INIT"
last_log = -100
last_status = -100
original_debug_power = None
telemetry_warnings = set()

path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    LOG_FILE
)

# Не перезаписываем телеметрию предыдущего успешного полёта.
# Первый запуск создаёт исходное имя.
base_path = path
suffix = 0
while True:
    try:
        logfile = open(path, "x", newline="", encoding="utf-8")
        break
    except FileExistsError:
        suffix += 1
        stem, ext = os.path.splitext(base_path)
        path = f"{stem}_{datetime.now():%Y%m%d_%H%M%S}_{suffix}{ext}"
print("Новый журнал:", path, flush=True)

writer = csv.writer(logfile)

writer.writerow([
    "time",
    "phase",
    "stage",
    "altitude",
    "surface_altitude",
    "vertical_speed",
    "surface_speed",
    "apoapsis",
    "periapsis",
    "thrust",
    "mass",
    "throttle",
    "charge",
    "parts",
    "object_type", "object_name", "situation", "event",
    "orbit_speed", "dynamic_pressure", "atmosphere_density",
    "x", "y", "z", "vx", "vy", "vz",
    "dir_x", "dir_y", "dir_z", "pitch", "heading",
    "specific_impulse", "available_thrust", "g_force",
    "chute_command_sent", "debug_power", "debug_attitude"
])
logfile.flush()


# ====================================================
# ОБЩИЕ ФУНКЦИИ
# ====================================================

def elapsed():
    return sc.ut - START_UT


def set_phase(name):
    global phase
    phase = name
    print("\nЭТАП:", name, flush=True)


def normal_time():
    if sc.rails_warp_factor != 0:
        sc.rails_warp_factor = 0

    if sc.physics_warp_factor != 0:
        sc.physics_warp_factor = 0


def fail(message):
    try:
        normal_time()
        control.throttle = 0
    except Exception:
        pass

    raise RuntimeError(message)


def charge():
    try:
        return vessel.resources.amount("ElectricCharge")
    except Exception:
        return 0.0


def optional_telemetry(label, getter, default=None):
    """Не подменяем недоступное измерение нулём: в CSV будет пустое поле."""
    try:
        return getter()
    except Exception as error:
        if label not in telemetry_warnings:
            print(f"Телеметрия {label} недоступна: {error}", flush=True)
            telemetry_warnings.add(label)
        return default


def record(force=False, *, obj=None, obj_flight=None,
           chute_command_sent=None, event=""):
    global last_log

    ut = sc.ut
    if not force and ut - last_log < 1:
        return

    is_eva = obj is not None
    target = obj if is_eva else vessel
    f = obj_flight if is_eva else flight
    if f is None:
        f = target.flight(body.reference_frame)
    target_orbit = optional_telemetry("orbit", lambda: target.orbit)
    # KSP использует собственные оси планетоцентрической системы.
    # Положение и скорость записываются в одной невращающейся системе.
    inertial = body.non_rotating_reference_frame
    pos = optional_telemetry("position", lambda: target.position(inertial), (None,)*3)
    vel = optional_telemetry("velocity", lambda: target.velocity(inertial), (None,)*3)
    direction = optional_telemetry("direction", lambda: target.direction(inertial), (None,)*3)
    orbit_speed = math.hypot(*vel) if all(v is not None for v in vel) else None
    get = optional_telemetry

    writer.writerow([
        round(ut - START_UT, 2),
        phase,
        None if is_eva else get("stage", lambda: control.current_stage),
        get("altitude", lambda: f.mean_altitude),
        get("surface_altitude", lambda: f.surface_altitude),
        get("vertical_speed", lambda: f.vertical_speed),
        get("surface_speed", lambda: f.speed),
        get("apoapsis", lambda: target_orbit.apoapsis_altitude),
        get("periapsis", lambda: target_orbit.periapsis_altitude),
        None if is_eva else get("thrust", lambda: target.thrust),
        get("mass", lambda: target.mass),
        None if is_eva else get("throttle", lambda: control.throttle),
        None if is_eva else get("charge", lambda: target.resources.amount("ElectricCharge")),
        get("parts", lambda: len(target.parts.all)),
        "EVA" if is_eva else "VESSEL",
        get("object_name", lambda: target.name),
        get("situation", lambda: str(target.situation)),
        event,
        orbit_speed,
        get("dynamic_pressure", lambda: f.dynamic_pressure),
        get("atmosphere_density", lambda: f.atmosphere_density),
        *pos, *vel, *direction,
        get("pitch", lambda: f.pitch),
        get("heading", lambda: f.heading),
        None if is_eva else get("specific_impulse", lambda: target.specific_impulse),
        None if is_eva else get("available_thrust", lambda: target.available_thrust),
        get("g_force", lambda: f.g_force),
        chute_command_sent,
        DEBUG_POWER, DEBUG_ATTITUDE
    ])

    logfile.flush()
    last_log = ut


def status(force=False):
    global last_status

    if not force and sc.ut - last_status < 5:
        return

    print(
        f"t={elapsed():.0f} c | "
        f"h={flight.mean_altitude:.0f} м | "
        f"Ap={orbit.apoapsis_altitude:.0f} м | "
        f"Pe={orbit.periapsis_altitude:.0f} м | "
        f"stage={control.current_stage}",
        flush=True
    )

    last_status = sc.ut


def stage(expected, name):
    normal_time()

    actual = control.current_stage

    if actual != expected:
        fail(
            f"{name}: ожидалась стадия "
            f"{expected}, фактически {actual}"
        )

    if expected <= 0:
        fail("Недопустимое переключение стадии")

    old_count = len(vessel.parts.all)
    old_mass = vessel.mass

    print("\n>>>", name, flush=True)

    record(force=True, event=f"BEFORE_STAGE_{expected}")
    control.activate_next_stage()
    time.sleep(1)

    new_stage = control.current_stage

    print("Стадия:", expected, "->", new_stage)

    print(
        "Деталей:",
        old_count,
        "->",
        len(vessel.parts.all)
    )

    print(
        "Изменение массы за интервал переключения:",
        round(old_mass - vessel.mass, 1),
        "кг"
    )

    if new_stage != expected - 1:
        fail("Нарушена последовательность стадий")

    record(force=True, event=f"AFTER_STAGE_{new_stage}")


def prepare_power():
    global original_debug_power
    if not DEBUG_POWER:
        return

    print("\nИспытательный режим питания")

    try:
        original_debug_power = conn.debug.infinite_electricity
        conn.debug.infinite_electricity = True

        conn.debug.fill_resources(
            "ElectricCharge",
            vessel
        )

        if not conn.debug.infinite_electricity:
            fail("Бесконечное питание не включено")

        print(
            "Электричество:",
            round(charge(), 2)
        )

    except Exception as error:
        fail(
            "Не удалось настроить питание: "
            + str(error)
        )


def has_capsule(candidate):
    try:
        for part in candidate.parts.all:
            if "kv1pod" in part.name.lower():
                return True
    except Exception:
        pass

    return False


def refresh_capsule():
    global vessel, control, ap
    global orbit, flight, surface

    if not has_capsule(vessel):
        candidates = []

        for candidate in sc.vessels:
            try:
                if (
                    candidate.orbit.body.name == "Kerbin"
                    and has_capsule(candidate)
                ):
                    candidates.append(candidate)
            except Exception:
                pass

        if len(candidates) != 1:
            fail(
                "Не удалось однозначно определить "
                "спускаемую капсулу"
            )

        vessel = candidates[0]

    sc.active_vessel = vessel

    control = vessel.control
    ap = vessel.auto_pilot
    orbit = vessel.orbit

    flight = vessel.flight(body.reference_frame)
    surface = flight

    print("Капсула:", vessel.name)


def retro_engine():
    for engine in vessel.parts.engines:
        if RETRO_ENGINE_NAME in engine.part.name.lower():
            return engine

    return None


def preflight():
    set_phase("PREFLIGHT")

    print("Корабль:", vessel.name)
    print("Стадия:", control.current_stage)

    if not has_capsule(vessel):
        fail("Капсула KV-1 не обнаружена")

    if not vessel.crew:
        fail(
            "В капсуле нет космонавта. "
            "Добавь кербонавта перед стартом."
        )

    engine = retro_engine()

    if engine is None:
        fail("Тормозной двигатель не найден")

    print("Космонавт:", vessel.crew[0].name)
    print("Тормозной двигатель:", engine.part.name)

    prepare_power()
    record(force=True)


# ====================================================
# ПЕРЕМОТКА
# ====================================================

def coast_to_ut(target_ut):
    normal_time()

    remaining = target_ut - sc.ut

    if remaining <= 0:
        return

    if remaining > 140:
        sc.warp_to(
            target_ut - 70,
            max_rails_rate=1000,
            max_physics_rate=1
        )

    remaining = target_ut - sc.ut

    if remaining > 15:
        sc.warp_to(
            target_ut - 5,
            max_rails_rate=100,
            max_physics_rate=1
        )

    normal_time()

    deadline = time.monotonic() + max(30, 2 * max(0, target_ut - sc.ut) + 10)
    while sc.ut < target_ut:
        if time.monotonic() > deadline:
            fail("Игровое время не достигло цели перемотки")
        time.sleep(0.1)


# ====================================================
# ПРОГРАММА НАКЛОНА
# ====================================================

def pitch_for_altitude(alt):
    if alt <= TURN_START:
        return 90.0

    if alt >= TURN_END:
        return 8.0

    fraction = (
        (alt - TURN_START)
        / (TURN_END - TURN_START)
    )

    return 90.0 - 82.0 * fraction


def throttle_for_q():
    q = surface.dynamic_pressure

    if q <= MAX_Q:
        return 1.0

    return max(0.55, MAX_Q / max(q, 1))


# ====================================================
# СТАРТ
# ====================================================

def launch():
    set_phase("LAUNCH")
    normal_time()

    if control.current_stage != 7:
        fail("Для запуска нужна стадия 7")

    control.sas = False
    control.rcs = False
    control.throttle = 0

    ap.target_pitch_and_heading(
        90,
        HEADING
    )

    ap.engaged = True

    time.sleep(2)

    control.throttle = 1

    stage(7, "Запуск двигателей")

    time.sleep(2)

    if vessel.thrust < 100:
        fail("Двигатели не создают тягу")

    twr = (
        vessel.thrust
        / (vessel.mass * body.surface_gravity)
    )

    print("TWR:", round(twr, 2))

    if twr < 1.05:
        fail("Недостаточная тяговооружённость")

    stage(6, "Освобождение креплений")

    print("\nСТАРТ!")


# ====================================================
# АКТИВНЫЙ РАЗГОН
# ====================================================

def ascent():
    set_phase("ASCENT")

    boosters_done = False
    core_done = False
    no_thrust_since = None

    while True:
        t = elapsed()
        alt = flight.mean_altitude
        apo = orbit.apoapsis_altitude

        record()
        status()

        if t > 650:
            fail("Слишком долгий разгон")

        if alt < -100:
            fail("Ракета упала")

        if (
            t > 10
            and alt < 3000
            and flight.vertical_speed < -15
        ):
            fail("Ракета теряет высоту")

        normal_time()

        pitch = pitch_for_altitude(alt)

        ap.target_pitch_and_heading(
            float(pitch),
            float(HEADING)
        )

        control.throttle = throttle_for_q()

        if (
            not boosters_done
            and t >= BOOSTER_TIME
        ):
            set_phase("BOOSTER SEPARATION")
            stage(5, "Отделение боковых блоков")

            boosters_done = True
            set_phase("CORE ASCENT")

        if boosters_done and not core_done:
            if (
                control.throttle > 0.5
                and vessel.thrust < 100
            ):
                if no_thrust_since is None:
                    no_thrust_since = elapsed()

                elif elapsed() - no_thrust_since > 2:
                    set_phase("CORE SEPARATION")
                    stage(4, "Отделение центрального блока")

                    core_done = True
                    no_thrust_since = None
                    set_phase("UPPER STAGE")

            else:
                no_thrust_since = None

        if core_done:
            if (
                control.current_stage == 3
                and control.throttle > 0.5
                and vessel.thrust < 100
            ):
                if no_thrust_since is None:
                    no_thrust_since = elapsed()

                elif elapsed() - no_thrust_since > 2:
                    set_phase("FINAL PROPULSION")
                    stage(3, "Последняя двигательная ступень")

                    control.throttle = 1
                    time.sleep(2)

                    if vessel.thrust < 100:
                        fail(
                            "Последний двигатель "
                            "не запустился"
                        )

                    no_thrust_since = None
            else:
                no_thrust_since = None

        if boosters_done and apo >= TARGET_AP:
            normal_time()
            control.throttle = 0

            if not core_done:
                stage(4, "Отделение центрального блока")

            print("\nРасчётная высота апоцентра достигла цели")
            return

        time.sleep(0.1)


# ====================================================
# ФОРМИРОВАНИЕ ОРБИТЫ
# ====================================================

def circularize():
    normal_time()
    set_phase("ORBIT PREPARATION")

    control.throttle = 0

    ap.reference_frame = vessel.orbital_reference_frame
    ap.target_direction = (0, 1, 0)
    ap.engaged = True

    time.sleep(2)

    if vessel.available_thrust < 100:
        if control.current_stage == 3:
            stage(3, "Орбитальная ступень")
            control.throttle = 0
        else:
            fail("Нет двигателя для выхода на орбиту")

    mu = body.gravitational_parameter
    r = orbit.apoapsis
    a = orbit.semi_major_axis

    if r <= 0 or a <= 0:
        fail("Ошибка параметров орбиты")

    v1_squared = mu * (2 / r - 1 / a)
    if not math.isfinite(v1_squared) or v1_squared < 0:
        fail("Некорректная расчётная скорость в апоцентре")
    v1 = math.sqrt(v1_squared)

    v2 = math.sqrt(mu / r)

    dv = max(0, v2 - v1)

    burn_time = (
        dv * vessel.mass
        / max(vessel.available_thrust, 1)
    )

    print(
        "Расчётное delta-v:",
        round(dv, 1), "м/с"
    )

    set_phase("COAST")

    coast_deadline = time.monotonic() + 600
    while orbit.time_to_apoapsis > burn_time / 2:
        if time.monotonic() > coast_deadline:
            fail("Превышено время ожидания орбитального манёвра")
        record()
        status()

        if (
            flight.mean_altitude < 25000
            and flight.vertical_speed < 0
        ):
            fail("Ракета снижается до манёвра")

        if (
            flight.mean_altitude > 75000
            and orbit.time_to_apoapsis >
            burn_time / 2 + 90
        ):
            try:
                sc.rails_warp_factor = 2
            except Exception:
                normal_time()
        else:
            normal_time()

        time.sleep(0.2)

    normal_time()
    set_phase("ORBITAL BURN")

    control.throttle = 1
    time.sleep(1)

    if vessel.thrust < 100:
        if control.current_stage == 3:
            stage(3, "Запуск последнего двигателя")
        else:
            fail("Нет тяги для орбитального манёвра")

    burn_start = time.monotonic()

    while orbit.periapsis_altitude < TARGET_PE:
        record()
        status()

        if (
            flight.mean_altitude < 30000
            and flight.vertical_speed < 0
        ):
            fail("Возвращение в атмосферу")

        if vessel.thrust < 100:
            if control.current_stage == 3:
                stage(3, "Последний двигатель")
            else:
                fail("Закончилось топливо")

        remaining = (
            TARGET_PE - orbit.periapsis_altitude
        )

        if remaining < 5000:
            control.throttle = 0.2
        elif remaining < 20000:
            control.throttle = 0.5
        else:
            control.throttle = 1

        if time.monotonic() - burn_start > 240:
            fail("Превышено время манёвра")

        time.sleep(0.1)

    control.throttle = 0
    normal_time()

    record(force=True, event="ORBIT_FORMED")
    print("\nОРБИТА СФОРМИРОВАНА")

    print("Апоцентр:", round(orbit.apoapsis_altitude))
    print("Перицентр:", round(orbit.periapsis_altitude))

    if orbit.periapsis_altitude < ATMOSPHERE:
        fail("Орбита пересекает атмосферу")


# ====================================================
# ОРБИТАЛЬНЫЙ ПОЛЁТ
# ====================================================

def orbital_flight():
    set_phase("ORBITAL FLIGHT")

    normal_time()
    control.throttle = 0
    ap.engaged = False

    if orbit.periapsis_altitude < ATMOSPHERE:
        fail("Неустойчивая орбита")

    orbit_start_ut = sc.ut
    period = orbit.period

    if not math.isfinite(period) or period <= 0:
        fail("Некорректный период орбиты")

    print(
        "\nПериод орбиты:",
        round(period / 60, 2), "мин"
    )

    print(
        "Расчётная длительность до начала последнего витка:",
        round((ORBIT_COUNT - 1) * period / 3600, 2),
        "часа игрового времени"
    )

    for number in range(1, ORBIT_COUNT):
        if orbit.periapsis_altitude < ATMOSPHERE:
            fail("Орбита пересекла атмосферу")

        target = (
            orbit_start_ut + number * period
        )

        coast_to_ut(target)

        print(
            f"\nЗавершение витка "
            f"{number}/{ORBIT_COUNT}"
        )
        record(force=True, event=f"ORBIT_{number}_COMPLETE")
        status(force=True)

    print(
        "\nНАЧАЛСЯ",
        ORBIT_COUNT,
        "-Й ВИТОК"
    )

    set_phase("FINAL ORBIT")


# ====================================================
# ОРИЕНТАЦИЯ ПРОТИВ СКОРОСТИ
# ====================================================

def angle_error(frame):
    x, y, z = vessel.direction(frame)

    magnitude = math.sqrt(
        x*x + y*y + z*z
    )

    if magnitude < 1e-8:
        return 180.0

    cosine = -y / magnitude
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))


def force_retrograde(frame):
    if DEBUG_ATTITUDE:
        conn.debug.set_direction(
            (0, -1, 0),
            0.0,
            frame,
            vessel
        )


def aim_retrograde():
    normal_time()

    frame = vessel.orbit_speed_reference_frame

    control.throttle = 0
    control.sas = False

    ap.reference_frame = frame
    ap.target_direction = (0, -1, 0)
    ap.engaged = True

    print("\nРазворот на ретроград...")

    deadline = time.monotonic() + 60

    while time.monotonic() < deadline:
        force_retrograde(frame)

        error = angle_error(frame)

        if error < 10:
            print(
                "Ошибка ориентации:",
                round(error, 2),
                "град."
            )
            return frame

        time.sleep(0.2)

    fail("Не удалось направить корабль на ретроград")


# ====================================================
# ТОРМОЖЕНИЕ С ОРБИТЫ
# ====================================================

def deorbit():
    set_phase("DEORBIT PREPARATION")
    normal_time()

    control.throttle = 0

    if orbit.periapsis_altitude < ATMOSPHERE:
        print("Аппарат уже идёт на снижение")
        return

    if control.current_stage != 2:
        fail(
            "Торможение требует стадии 2. "
            "Фактическая стадия: "
            + str(control.current_stage)
        )

    engine = retro_engine()

    if engine is None:
        fail("Малый тормозной двигатель не найден")

    print("Двигатель:", engine.part.name)
    print("Есть топливо:", engine.has_fuel)

    if not engine.has_fuel:
        fail(
            "Малый двигатель не имеет доступа "
            "к топливу. Нужно исправить ракету."
        )

    # Подготовка к торможению у апоцентра.
    apo_ut = sc.ut + orbit.time_to_apoapsis

    if apo_ut - sc.ut < 240:
        apo_ut += orbit.period
        print("Недостаточно времени на подготовку: выбран следующий апоцентр")

    coast_to_ut(apo_ut - 180)

    set_phase("RETROGRADE AIM")
    frame = aim_retrograde()

    # Отдельная активация малого двигателя.
    set_phase("RETRO ENGINE ACTIVATION")

    for other in vessel.parts.engines:
        if (
            other != engine
            and other.active
            and other.can_shutdown
        ):
            other.active = False

    engine.active = True

    time.sleep(1)

    if not engine.active:
        fail("Малый двигатель не активировался")

    if not engine.has_fuel:
        fail("Нет топлива после активации двигателя")

    print("Тормозной двигатель активирован")

    # Если подготовка затянулась,
    # переносим манёвр на следующий апоцентр.
    if sc.ut > apo_ut - 15:
        apo_ut = sc.ut + orbit.time_to_apoapsis
        if apo_ut - sc.ut < 15:
            apo_ut += orbit.period
        print("Подготовка затянулась: время торможения пересчитано")

    burn_ut = apo_ut - 10

    if burn_ut > sc.ut:
        coast_to_ut(burn_ut)

    normal_time()
    force_retrograde(frame)

    if angle_error(frame) > 15:
        fail("Неправильная ориентация перед торможением")

    set_phase("RETRO BURN")

    initial_pe = orbit.periapsis_altitude

    control.throttle = 0.3
    time.sleep(2)

    if engine.thrust < 10:
        fail(
            "Двигатель включён, но тяги нет. "
            "Проверь топливные соединения."
        )

    burn_start = time.monotonic()

    while orbit.periapsis_altitude > DEORBIT_PE:
        record()
        status()

        force_retrograde(frame)

        error = angle_error(frame)

        if error > 20:
            fail(
                "Потеря ретроградной ориентации: "
                + str(round(error, 1))
            )

        if engine.thrust < 10 or not engine.has_fuel:
            fail("Тормозной двигатель потерял тягу")

        current_pe = orbit.periapsis_altitude

        if (
            time.monotonic() - burn_start > 12
            and current_pe >= initial_pe - 1000
        ):
            fail(
                "Перицентр не снижается. "
                "Манёвр прекращён."
            )

        remaining = current_pe - DEORBIT_PE

        if remaining < 10000:
            control.throttle = 0.1
        elif remaining < 30000:
            control.throttle = 0.2
        else:
            control.throttle = 0.4

        if time.monotonic() - burn_start > 180:
            fail("Превышено время торможения")

        time.sleep(0.1)

    control.throttle = 0
    normal_time()

    print("\nТОРМОЖЕНИЕ ЗАВЕРШЕНО")
    print(
        "Перицентр:",
        round(orbit.periapsis_altitude),
        "м"
    )

    if orbit.periapsis_altitude >= ATMOSPHERE:
        fail("Орбита всё ещё выше атмосферы")

    record(force=True)


# ====================================================
# ОТДЕЛЕНИЕ СПУСКАЕМОЙ КАПСУЛЫ
# ====================================================

def separate_capsule():
    set_phase("CAPSULE SEPARATION")

    normal_time()
    control.throttle = 0

    ap.engaged = False

    if control.current_stage != 2:
        fail("Неверная стадия для отделения")

    # Теперь торможение уже выполнено.
    stage(2, "Отделение от верхней ступени")

    time.sleep(1)
    refresh_capsule()

    if control.current_stage != 1:
        fail("Ожидалась стадия 1")

    stage(1, "Отделение спускаемой капсулы")

    time.sleep(2)
    refresh_capsule()

    if control.current_stage != 0:
        fail("Отделение капсулы не подтверждено")

    print("\nСПУСКАЕМЫЙ АППАРАТ ОТДЕЛЁН")

    record(force=True)


# ====================================================
# ВХОД В АТМОСФЕРУ
# ====================================================

def atmospheric_descent():
    set_phase("DESCENT")

    separate_capsule()

    control.throttle = 0

    # Пассивный спуск капсулы.
    # В испытательном режиме ориентация
    # поддерживается отладочной командой.
    surface_frame = vessel.surface_speed_reference_frame

    if DEBUG_ATTITUDE:
        conn.debug.set_direction(
            (0, -1, 0),
            0.0,
            surface_frame,
            vessel
        )

    deadline = sc.ut + 10000

    while flight.mean_altitude > 120000:
        record()
        status()

        if sc.ut > deadline:
            fail("Не удалось приблизиться к атмосфере")

        t_pe = orbit.time_to_periapsis

        if t_pe > 500:
            target = sc.ut + min(t_pe - 480, 120)

            sc.warp_to(
                target,
                max_rails_rate=1000,
                max_physics_rate=1
            )
        else:
            normal_time()
            time.sleep(0.2)

    normal_time()

    while flight.mean_altitude > ATMOSPHERE:
        record()
        status()

        if sc.ut > deadline:
            fail("Вход в атмосферу не состоялся")

        time.sleep(0.1)

    set_phase("ATMOSPHERIC ENTRY")
    print("\nВХОД В АТМОСФЕРУ")

    last_aim = time.monotonic()

    while True:
        alt = flight.surface_altitude
        speed = surface.speed
        vs = flight.vertical_speed

        record()
        status()

        if (
            DEBUG_ATTITUDE
            and time.monotonic() - last_aim > 2
            and alt > EJECTION_ALT
        ):
            conn.debug.set_direction(
                (0, -1, 0),
                0.0,
                surface_frame,
                vessel
            )

            last_aim = time.monotonic()

        # Катапультирование моделируем
        # выходом EVA через люк.
        if (
            alt <= EJECTION_ALT
            and alt >= MIN_EJECTION_ALT
            and speed <= MAX_EJECTION_SPEED
            and vs < 0
        ):
            normal_time()

            print("\nУСЛОВИЯ ВЫХОДА ДОСТИГНУТЫ")
            print("Высота:", round(alt), "м")
            print("Скорость:", round(speed, 1), "м/с")
            record(force=True, event="EJECTION_CONDITIONS_MET")

            return

        if alt < MIN_EJECTION_ALT:
            fail(
                "Высота для безопасного выхода "
                "упущена. Космонавт остался "
                "в капсуле."
            )

        if sc.ut > deadline:
            fail("Превышено время атмосферного спуска")

        time.sleep(0.1)


# ====================================================
# ЛИЧНЫЙ ПАРАШЮТ КОСМОНАВТА
# ====================================================

def deploy_eva_parachute(eva):
    """
    Попытка открыть личный парашют
    кербонавта через kRPC.

    Возвращает True, если команда
    была отправлена.
    """

    found_module = False

    for part in eva.parts.all:
        for module in part.modules:
            if "evachute" not in module.name.lower():
                continue

            found_module = True

            for event in module.event_list:
                event_name = event.name.lower()

                if "deploy" not in event_name:
                    continue

                if "chute" not in event_name:
                    continue

                try:
                    if event.active:
                        event.trigger()

                        print(
                            "Команда раскрытия отправлена:",
                            event.name
                        )

                        return True
                except Exception as error:
                    print(
                        "Ошибка события парашюта:",
                        error
                    )

            for action in module.action_list:
                action_name = action.name.lower()

                if (
                    "deploy" in action_name
                    and "chute" in action_name
                ):
                    try:
                        action.activated = True

                        print(
                            "Действие парашюта вызвано:",
                            action.name
                        )

                        return True

                    except Exception as error:
                        print(
                            "Ошибка действия парашюта:",
                            error
                        )

    if not found_module:
        print(
            "Модуль ModuleEvaChute не обнаружен"
        )

    # Дополнительная попытка стандартным
    # управлением парашютами.
    try:
        eva.control.parachutes = True

        print(
            "Отправлена стандартная команда "
            "управления парашютами"
        )

        return True

    except Exception as error:
        print(
            "Стандартное управление не сработало:",
            error
        )

    return False


# ====================================================
# ВЫХОД КОСМОНАВТА ИЗ КАПСУЛЫ
# ====================================================

def eject_cosmonaut():
    set_phase("COSMONAUT EJECTION")

    normal_time()

    control.throttle = 0

    try:
        ap.engaged = False
    except Exception:
        pass

    crew = vessel.crew

    if not crew:
        fail("В капсуле нет космонавта")

    cosmonaut = crew[0]

    print("\nКОСМОНАВТ:", cosmonaut.name)
    print("ВЫХОД ИЗ КАПСУЛЫ")

    try:
        eva = cosmonaut.eva()

    except Exception as error:
        fail(
            "Не удалось выполнить EVA. "
            "Возможная причина — закрытый "
            "или перекрытый люк. "
            + str(error)
        )

    time.sleep(1)

    sc.active_vessel = eva
    record(force=True, obj=eva, event="EVA_CREATED")

    print("Объект EVA создан:", eva.name)

    # После выхода космонавт может
    # оставаться на лестнице или люке.
    try:
        eva.control.release_ladder()

        print("Команда отпустить лестницу отправлена")

    except Exception as error:
        print(
            "Не удалось отпустить лестницу:",
            error
        )

    time.sleep(1)

    record(force=True, obj=eva, event="EVA_RELEASE_ATTEMPT")
    return eva


# ====================================================
# СПУСК КОСМОНАВТА НА ПАРАШЮТЕ
# ====================================================

def cosmonaut_descent(eva):
    set_phase("COSMONAUT DESCENT")

    eva_flight = eva.flight(body.reference_frame)

    chute_command_sent = False
    last_attempt = -100.0
    last_print = -100.0

    deadline = sc.ut + 4000

    while True:
        alt = eva_flight.surface_altitude
        vs = eva_flight.vertical_speed

        # Проверяем именно кербонавта,
        # а не оставленную капсулу.
        if (
            eva.situation == sc.VesselSituation.landed
            or eva.situation == sc.VesselSituation.splashed
        ):
            set_phase("COSMONAUT LANDED")
            record(force=True, obj=eva, obj_flight=eva_flight,
                   chute_command_sent=chute_command_sent, event="LANDING")

            print("\n================================")
            print("КОСМОНАВТ ДОСТИГ ПОВЕРХНОСТИ")
            print("Имя:", eva.name)
            print(
                "Время с начала миссии:",
                round(elapsed() / 3600, 3),
                "ч"
            )
            print("================================")

            return

        if (
            alt <= CHUTE_ALT
            and alt > 1000
            and not chute_command_sent
            and sc.ut - last_attempt > 2
        ):
            last_attempt = sc.ut

            print(
                "\nПопытка раскрытия личного парашюта"
            )

            chute_command_sent = (
                deploy_eva_parachute(eva)
            )
            record(force=True, obj=eva, obj_flight=eva_flight,
                   chute_command_sent=chute_command_sent,
                   event="CHUTE_COMMAND_SENT" if chute_command_sent else "CHUTE_COMMAND_FAILED")

        record(obj=eva, obj_flight=eva_flight,
               chute_command_sent=chute_command_sent)

        if sc.ut - last_print >= 3:
            print(
                f"Космонавт | "
                f"h={alt:.0f} м | "
                f"Vy={vs:.1f} м/с | "
                f"команда парашюту="
                f"{chute_command_sent}",
                flush=True
            )

            last_print = sc.ut

        if alt < 1500 and not chute_command_sent:
            fail(
                "Не удалось подать команду "
                "на личный парашют. "
                "Переключись на кербонавта "
                "и нажми P вручную."
            )

        if sc.ut > deadline:
            fail("Превышено время спуска космонавта")

        time.sleep(0.2)


# ====================================================
# ГЛАВНАЯ ПРОГРАММА
# ====================================================

try:
    preflight() # предполётная проверка.

    already_orbiting = (
        orbit.periapsis_altitude >= ATMOSPHERE
    )

    if already_orbiting:
        print("\nКОРАБЛЬ УЖЕ НА ОРБИТЕ")

        if RETURN_NOW_IF_ORBITING:
            print(
                "Пропускаем взлёт и ожидание 17-го витка. "
                "Проверяем возвращение."
            )
        else:
            orbital_flight()

    else:
        launch() # запуск ракеты.
        ascent() # набор высоты, наклон ракеты и отделение ступеней
        circularize() # формирование орбиты.
        orbital_flight() # движение по орбите.

    # Торможение с орбиты
    deorbit()

    # Отделение капсулы и вход в атмосферу
    atmospheric_descent()

    # Выход космонавта
    eva_vessel = eject_cosmonaut()

    # Спуск космонавта на личном парашюте
    cosmonaut_descent(eva_vessel)

    set_phase("COMPLETE")

    print("\nМИССИЯ ВОСТОК-2 ЗАВЕРШЕНА")

except KeyboardInterrupt:
    print("\nОстановлено пользователем")
    raise SystemExit(130)

except Exception as error:
    print("\nОШИБКА:", error)
    print("Этап:", phase)
    traceback.print_exc()
    raise SystemExit(1)

finally:
    try:
        normal_time()
        control.throttle = 0
        ap.engaged = False
    except Exception:
        pass

    if original_debug_power is not None:
        try:
            conn.debug.infinite_electricity = original_debug_power
        except Exception as error:
            print("Не удалось восстановить исходный режим питания:", error)

    logfile.flush()
    logfile.close()

    print("\nПрограмма остановлена")
    print("Журнал:", path)
