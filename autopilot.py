import krpc
import time
import math
import csv

# НАСТРОЙКИ ПОЛЁТА (метры, секунды, градусы, паскали)
TARGET_AP = 100000       # Целевой апоцентр
TARGET_PE = 75000        # Целевой перицентр
HEADING = 90            # Курс на восток
TURN_START = 1200       # Начало наклона ракеты
TURN_END = 48000         # Конец наклона ракеты
MAX_Q = 35000            # Порог скоростного напора
BOOSTER_TIME = 65        # Время отделения боковых блоков
ORBIT_COUNT = 17         # Возвращение после 16 полных периодов
ATMOSPHERE = 70000       # Граница атмосферы
DEORBIT_PE = 25000       # Перицентр после торможения
EJECTION_ALT = 7000      # Верхняя граница высоты выхода
MIN_EJECTION_ALT = 2800  # Нижняя граница высоты выхода
MAX_EJECTION_SPEED = 200 # Максимальная скорость выхода
CHUTE_ALT = 6500         # Высота подачи команды парашюту


def normal_time():
    if space_center.rails_warp_factor != 0:
        space_center.rails_warp_factor = 0
    if space_center.physics_warp_factor != 0:
        space_center.physics_warp_factor = 0

def record(force=False, event=""):
    global last_log

    flight_time = space_center.ut - start_time
    if not force and flight_time - last_log < 1:
        return

    if cosmonaut_out:
        row = [flight_time, phase, "EVA", None,
               flight.mean_altitude, flight.surface_altitude,
               flight.speed, flight.vertical_speed,
               None, None, vessel.mass, None, None, None]
    else:
        row = [flight_time, phase, "VESSEL", control.current_stage,
               flight.mean_altitude, flight.surface_altitude,
               flight.speed, flight.vertical_speed,
               orbit.apoapsis_altitude, orbit.periapsis_altitude,
               vessel.mass, vessel.thrust, control.throttle,
               flight.dynamic_pressure]

    # Пространственные координаты и компоненты скорости
    row.extend(vessel.position(inertial_frame))
    row.extend(vessel.velocity(inertial_frame))

    # Плотность атмосферы
    try:
        row.append(flight.atmosphere_density)
    except Exception:
        row.append(None)

    if cosmonaut_out:
        row.extend([None, None, None, None, None, None, None])
    else:
        try:
            extra = list(vessel.direction(inertial_frame))
            extra.extend([flight.pitch, flight.heading,
                          vessel.available_thrust,
                          vessel.specific_impulse])
            row.extend(extra)
        except Exception:
            row.extend([None, None, None, None, None, None, None])

    row.extend([event, chute_command_sent])
    writer.writerow(row)
    logfile.flush() # Передаём накопленные в буфере Python данные операционной системе, не дожидаясь закрытия файла.(Защита от потери телеметрии при завершении программы)
    last_log = flight_time

# Переход на следующий этап полёта
def begin(name):
    global phase
    phase = name
    print(name)
    record(True, name)

# контроль выполнения этапа и времени
def step(deadline):
    if time.monotonic() > deadline:
        raise RuntimeError("Превышено время этапа: " + phase)
    record()
    time.sleep(0.1)

# После отделения нужно продолжить управление пилотируемой капсулой.
def select_capsule():
    global vessel, control, orbit, autopilot, flight

    capsules = []
    for craft in space_center.vessels:
        if craft.orbit.body.name == body.name and craft.crew:
            for part in craft.parts.all:
                if "kv1pod" in part.name.lower():
                    capsules.append(craft)
                    break

    if len(capsules) != 1:
        raise RuntimeError("Не удалось однозначно определить капсулу KV-1")

    vessel = capsules[0]
    space_center.active_vessel = vessel
    control = vessel.control
    orbit = vessel.orbit
    autopilot = vessel.auto_pilot
    flight = vessel.flight(body.reference_frame)

# Переключение ступени по схеме нашей ракеты.
def stage(number):
    normal_time()
    if control.current_stage != number:
        raise RuntimeError("Неверный номер ступени")

    record(True, "BEFORE_STAGE_" + str(number))
    control.activate_next_stage()
    time.sleep(1)

    if number <= 2:
        select_capsule()
    if control.current_stage != number - 1:
        raise RuntimeError("Ступень не переключилась")

    print("Переключение ступени:", number, "->", number - 1)
    record(True, "AFTER_STAGE_" + str(number - 1))

# Перемотка до заданного момента игрового времени (UT).
def coast_to(target_time):
    normal_time()
    if target_time - space_center.ut > 140:
        space_center.warp_to(target_time - 70, max_rails_rate=1000,
                             max_physics_rate=1)
    if target_time - space_center.ut > 15:
        space_center.warp_to(target_time - 5, max_rails_rate=100,
                             max_physics_rate=1)
    normal_time()
    deadline = time.monotonic() + 180
    while space_center.ut < target_time:
        step(deadline)

# Вычислить необходимый угол тангажа ракеты в зависимости от её текущей высоты.
def pitch(altitude):
    if altitude <= TURN_START:
        return 90
    if altitude >= TURN_END:
        return 8
    return 90 - 82 * (altitude - TURN_START) / (TURN_END - TURN_START)

# Уменьшать тягу двигателей при слишком большом динамическом давлении.
def throttle_for_q(pressure):
    if pressure <= MAX_Q:
        return 1
    return max(0.55, MAX_Q / pressure)

# 1. ЗАПУСК
def launch():
    begin("LAUNCH")
    normal_time()
    control.sas = False
    control.rcs = False
    control.throttle = 0
    autopilot.target_pitch_and_heading(90, HEADING)
    autopilot.engaged = True
    time.sleep(2)

    control.throttle = 1
    stage(7)  # Запуск двигателей
    time.sleep(2)

    if vessel.thrust < 100:
        raise RuntimeError("Двигатели не запустились")
    twr = vessel.thrust / (vessel.mass * body.surface_gravity)
    print("Тяговооружённость:", round(twr, 2))
    if twr < 1.05:
        raise RuntimeError("Недостаточная тяговооружённость")
    stage(6)  # Освобождение креплений

# 2. НАБОР ВЫСОТЫ
def ascent():
    begin("ASCENT")
    deadline = time.monotonic() + 650
    no_thrust_since = None

    while True:
        altitude = flight.mean_altitude
        flight_time = space_center.ut - start_time

        autopilot.target_pitch_and_heading(pitch(altitude), HEADING)
        control.throttle = throttle_for_q(flight.dynamic_pressure)

        if control.current_stage == 5 and flight_time >= BOOSTER_TIME:
            stage(5)  # Боковые блоки

        if control.current_stage in (4, 3) and control.throttle > 0.5 and vessel.thrust < 100:
            if no_thrust_since is None:
                no_thrust_since = space_center.ut

            if space_center.ut - no_thrust_since > 2:
                stage(control.current_stage)
                no_thrust_since = None
        else:
            no_thrust_since = None

        if control.current_stage <= 4 and orbit.apoapsis_altitude >= TARGET_AP:
            control.throttle = 0
            if control.current_stage == 4:
                stage(4)
            return

        if flight_time > 650:
            raise RuntimeError("Слишком долгий разгон")
        if flight_time > 10 and altitude < 3000 and flight.vertical_speed < -15:
            raise RuntimeError("Ракета падает")
        step(deadline)

# 3. ВЫХОД НА ОРБИТУ
def circularize():
    begin("COAST")
    autopilot.reference_frame = vessel.orbital_reference_frame
    autopilot.target_direction = (0, 1, 0)
    autopilot.engaged = True
    time.sleep(2)

    if vessel.available_thrust < 100 and control.current_stage == 3:
        stage(3)
    if vessel.available_thrust < 100:
        raise RuntimeError("Нет двигателя для выхода на орбиту")

    mu = body.gravitational_parameter # Получаем гравитационный параметр планеты.
    r = orbit.apoapsis # Получаем расстояние от центра планеты до апоцентра.
    a = orbit.semi_major_axis # Получаем большую полуось текущей орбиты.

    if r <= 0 or a <= 0:
        raise RuntimeError("Некорректные параметры орбиты")
    speed_squared = mu * (2 / r - 1 / a) # Расчет скорости в апоцентре (виза-вива)
    if speed_squared < 0:
        raise RuntimeError("Некорректная скорость в апоцентре")

    speed_before = math.sqrt(speed_squared)
    circular_speed = math.sqrt(mu / r) # Расчет круговой скорости
    delta_v = max(0, circular_speed - speed_before) # Расчёт приращения скорости
    burn_time = delta_v * vessel.mass / vessel.available_thrust # Расчёт времени работы двигателя

    # Ожидание момента включения двигателя
    deadline = time.monotonic() + 600
    while orbit.time_to_apoapsis > burn_time / 2:
        if flight.mean_altitude < 25000 and flight.vertical_speed < 0:
            raise RuntimeError("Ракета снижается до манёвра")
        if flight.mean_altitude > 75000 and orbit.time_to_apoapsis > burn_time / 2 + 90:
            space_center.rails_warp_factor = 2 # ускорение времени
        else:
            normal_time()
        step(deadline)
    normal_time()

    begin("ORBITAL BURN")
    control.throttle = 1
    time.sleep(1)
    deadline = time.monotonic() + 240

    while orbit.periapsis_altitude < TARGET_PE:
        if vessel.thrust < 100:
            if control.current_stage == 3:
                stage(3)
            else:
                raise RuntimeError("Нет тяги для орбитального манёвра")

        remaining = TARGET_PE - orbit.periapsis_altitude
        if remaining < 5000:
            control.throttle = 0.2
        elif remaining < 20000:
            control.throttle = 0.5
        else:
            control.throttle = 1
        step(deadline)

    control.throttle = 0
    record(True)
    print("Орбита сформирована")

# 4. ОРБИТАЛЬНЫЙ ПОЛЁТ
def orbital_flight():
    begin("ORBITAL FLIGHT")
    autopilot.engaged = False
    period = orbit.period
    orbit_start = space_center.ut
    if not math.isfinite(period) or period <= 0:
        raise RuntimeError("Некорректный период орбиты")

    for number in range(1, ORBIT_COUNT):
        if orbit.periapsis_altitude < ATMOSPHERE:
            raise RuntimeError("Орбита пересекает атмосферу")
        coast_to(orbit_start + number * period)
        print("Завершён виток:", number)
        record(True)

# 5. ТОРМОЖЕНИЕ С ОРБИТЫ
def deorbit():
    begin("DEORBIT PREPARATION")
    if control.current_stage != 2:
        raise RuntimeError("Для торможения нужна ступень 2")
    engine = None
    for item in vessel.parts.engines:
        if "liquidenginemini.v2" in item.part.name.lower():
            engine = item
            break
    if engine is None or not engine.has_fuel:
        raise RuntimeError("Нет тормозного двигателя или топлива")

    apoapsis_time = space_center.ut + orbit.time_to_apoapsis # Определяем момент достижения апоцентра
    if orbit.time_to_apoapsis < 240:
        apoapsis_time += orbit.period
    coast_to(apoapsis_time - 180)

    # Выключаем остальные двигатели и включаем тормозной.
    for item in vessel.parts.engines:
        if item != engine and item.active and item.can_shutdown:
            item.active = False
    engine.active = True
    time.sleep(1)
    if not engine.active or not engine.has_fuel:
        raise RuntimeError("Тормозной двигатель не готов")

    if space_center.ut > apoapsis_time - 15:
        apoapsis_time = space_center.ut + orbit.time_to_apoapsis
        if orbit.time_to_apoapsis < 15:
            apoapsis_time += orbit.period
    coast_to(apoapsis_time - 10)

    frame = vessel.orbit_speed_reference_frame # (Получаем систему координат, связанную с вектором орбитальной скорости корабля.)
    control.sas = False
    autopilot.reference_frame = frame
    autopilot.target_direction = (0, -1, 0)
    autopilot.engaged = True
    connection.debug.set_direction((0, -1, 0), 0.0, frame, vessel) # Принудительно устанавливаем ориентацию корабля через отладочный интерфейс. (упрощение симуляции)

    begin("RETRO BURN")
    control.throttle = 0.3
    time.sleep(2)
    if engine.thrust < 10:
        raise RuntimeError("Нет тормозной тяги")
    deadline = time.monotonic() + 180

    while orbit.periapsis_altitude > DEORBIT_PE:
        connection.debug.set_direction((0, -1, 0), 0.0, frame, vessel)
        if engine.thrust < 10 or not engine.has_fuel:
            raise RuntimeError("Тормозной двигатель не создаёт тягу")

        remaining = orbit.periapsis_altitude - DEORBIT_PE
        if remaining < 10000:
            control.throttle = 0.1
        elif remaining < 30000:
            control.throttle = 0.2
        else:
            control.throttle = 0.4
        step(deadline)

    control.throttle = 0
    record(True)

# 6. ОТДЕЛЕНИЕ КАПСУЛЫ И СПУСК
def descent():
    begin("CAPSULE SEPARATION")
    autopilot.engaged = False
    stage(2)
    stage(1)

    begin("DESCENT")
    frame = vessel.surface_speed_reference_frame # Получаем систему координат, связанную с направлением скорости относительно вращающейся поверхности планеты.
    deadline = time.monotonic() + 10000
    last_aim = -2 # Создаём переменную для хранения момента последней установки ориентации капсулы.

    while True:
        altitude = flight.surface_altitude

        if time.monotonic() - last_aim >= 2:
            connection.debug.set_direction((0, -1, 0), 0.0, frame, vessel)
            last_aim = time.monotonic()

        if MIN_EJECTION_ALT <= altitude <= EJECTION_ALT:
            if flight.speed <= MAX_EJECTION_SPEED and flight.vertical_speed < 0:
                print("Условия выхода достигнуты:", round(altitude), "м,",
                      round(flight.speed, 1), "м/с", flush=True)
                record(True, "EJECTION_CONDITIONS_MET")
                return

        if altitude < MIN_EJECTION_ALT:
            raise RuntimeError("Упущена высота выхода космонавта")

        if flight.mean_altitude > 120000 and orbit.time_to_periapsis > 500:
            duration = min(orbit.time_to_periapsis - 480, 120)
            space_center.warp_to(space_center.ut + duration, max_rails_rate=1000, max_physics_rate=1)
            normal_time()
        step(deadline)

# 7. РАСКРЫТИЕ ПАРАШЮТА
def open_parachute():
    for part in vessel.parts.all:
        for module in part.modules:
            if "evachute" in module.name.lower():
                for event in module.event_list: # Перебираем события, предоставляемые модулем парашюта.
                    name = event.name.lower()
                    if "deploy" in name and "chute" in name and event.active:
                        try:
                            event.trigger()
                            return
                        except Exception:
                            pass
                for action in module.action_list: # Перебираем доступные действия модуля парашюта.
                    name = action.name.lower()
                    if "deploy" in name and "chute" in name:
                        try:
                            action.activated = True
                            return
                        except Exception:
                            pass
    # Запасная команда управления парашютами.
    vessel.control.parachutes = True

# 8. ВЫХОД КОСМОНАВТА И ПРИЗЕМЛЕНИЕ
def landing():
    global vessel, flight, cosmonaut_out, chute_command_sent

    normal_time()
    control.throttle = 0
    autopilot.engaged = False
    begin("COSMONAUT EJECTION")

    if not vessel.crew:
        raise RuntimeError("В капсуле нет космонавта")

    cosmonaut = vessel.crew[0]
    print("Выход из капсулы:", cosmonaut.name, flush=True)

    eva = cosmonaut.eva() # выход космонавта из корабля
    time.sleep(1)
    space_center.active_vessel = eva
    print("Объект EVA создан:", eva.name, flush=True)

    for attempt in range(3):
        try:
            eva.control.release_ladder()
        except Exception as error:
            print("Ошибка отпускания лестницы:", error, flush=True)
            time.sleep(1)
            continue

        time.sleep(1)

        try:
            if eva.control.ladder is None:
                break
        except AttributeError:
            print("Команда отпустить лестницу отправлена; состояние неизвестно")
            break
    else:
        raise RuntimeError("Не подтверждено отпускание лестницы")

    vessel = eva
    cosmonaut_out = True
    flight = vessel.flight(body.reference_frame)
    record(True, "EVA_RELEASE_ATTEMPT")

    begin("COSMONAUT DESCENT")
    deadline = time.monotonic() + 4000
    chute_command_sent = False
    last_attempt = -2

    while vessel.situation not in (space_center.VesselSituation.landed, space_center.VesselSituation.splashed):
        altitude = flight.surface_altitude

        if not chute_command_sent and 1000 < altitude <= CHUTE_ALT:
            if space_center.ut - last_attempt > 2:
                last_attempt = space_center.ut

                try:
                    open_parachute()
                    chute_command_sent = True
                except Exception as error:
                    print("Команда парашюту не выполнена:", error)

                if chute_command_sent:
                    record(True, "CHUTE_COMMAND_SENT")
        if altitude < 1500 and not chute_command_sent:
            raise RuntimeError("Не удалось подать команду парашюту")
        step(deadline)

    begin("COSMONAUT LANDED")
    print("Космонавт достиг поверхности")


# ГЛАВНАЯ ПРОГРАММА
if __name__ == "__main__":
    connection = krpc.connect(name="Vostok-2")
    space_center = connection.space_center
    vessel = space_center.active_vessel
    body = vessel.orbit.body
    control = vessel.control
    orbit = vessel.orbit
    autopilot = vessel.auto_pilot
    flight = vessel.flight(body.reference_frame)

    if body.name != "Kerbin":
        raise RuntimeError("Миссия рассчитана на Кербин")
    if not vessel.crew:
        raise RuntimeError("В корабле нет космонавта")
    if control.current_stage != 7:
        raise RuntimeError("Запускайте программу со стартовой площадки")

    inertial_frame = body.non_rotating_reference_frame
    start_time = space_center.ut
    last_log = -1
    phase = "INIT"
    cosmonaut_out = False
    chute_command_sent = False
    old_power = connection.debug.infinite_electricity
    filename = "vostok2_telemetry_" + str(int(time.time())) + ".csv"

    with open(filename, "x", newline="", encoding="utf-8") as logfile:
        writer = csv.writer(logfile)
        writer.writerow(["time", "phase", "object_type", "stage", "altitude",
                         "surface_altitude", "surface_speed", "vertical_speed",
                         "apoapsis", "periapsis", "mass", "thrust", "throttle",
                         "dynamic_pressure", "x", "y", "z", "vx", "vy", "vz",
                         "atmosphere_density", "dir_x", "dir_y", "dir_z",
                         "pitch", "heading", "available_thrust", "specific_impulse",
                         "event", "chute_command_sent"])
        try:
            # настраиваем электричество. (оно в итоге не расходуется)
            connection.debug.infinite_electricity = True
            connection.debug.fill_resources("ElectricCharge", vessel)

            launch() # запуск ракеты
            ascent() # набор высоты и отделение ступеней.
            circularize() # выход на орбиту.
            orbital_flight() # полёт по орбите (16 витков)
            deorbit() # торможение с орбиты.
            descent() # отделение капсулы и спуск.
            landing() # выход космонавта и приземление.
        finally:
            # При завершении или ошибке останавливаем тягу и перемотку.
            try:
                normal_time()
                if not cosmonaut_out:
                    control.throttle = 0
                    autopilot.engaged = False
            finally:
                connection.debug.infinite_electricity = old_power

    print("Телеметрия:", filename)