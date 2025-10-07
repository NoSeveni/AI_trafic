import traci
import numpy as np
import os
import sys
from sumolib import checkBinary
import time


class SumoEnvironment:
    def __init__(self, sumo_config_path, max_steps=1000, gui=False):  # Увеличили max_steps по умолчанию
        self.sumo_config = os.path.abspath(sumo_config_path)
        self.max_steps = max_steps
        self.gui = gui
        self.step_count = 0
        self.done = False

        if not os.path.exists(self.sumo_config):
            raise FileNotFoundError(f"Файл конфигурации не найден: {self.sumo_config}")

        self.tls_id = "J1"
        self.phases = None
        self.phase_duration = 10  # Можно уменьшить для более частого переключения
        self.connected = False
        self.state_size = None

        print(f"Инициализация среды SUMO (макс шагов: {max_steps})")

    def _start_sumo(self):
        sumo_binary = checkBinary('sumo-gui') if self.gui else checkBinary('sumo')
        sumo_cmd = [sumo_binary, "-c", self.sumo_config]

        print(f"Запуск SUMO: {' '.join(sumo_cmd)}")

        try:
            traci.start(sumo_cmd)
            self.connected = True
            self._initialize_traffic_light()
        except Exception as e:
            print(f"Ошибка при запуске SUMO: {e}")
            raise

    def _initialize_traffic_light(self):
        try:
            all_tls = traci.trafficlight.getIDList()
            print(f"Доступные светофоры: {all_tls}")

            if self.tls_id not in all_tls:
                self.tls_id = all_tls[0]

            logic = traci.trafficlight.getAllProgramLogics(self.tls_id)
            if logic and len(logic) > 0:
                self.phases = logic[0].phases
                print(f"Загружено {len(self.phases)} фаз")
            else:
                self._create_default_phases()
        except Exception as e:
            print(f"Ошибка при инициализации светофора: {e}")
            self._create_default_phases()

    def _create_default_phases(self):
        self.phases = [
            traci.trafficlight.Phase(30, "GGgrrrGGggrr"),
            traci.trafficlight.Phase(3, "yyyrrryyyrrr"),
            traci.trafficlight.Phase(30, "rrrGGgrrrGGg"),
            traci.trafficlight.Phase(3, "rrryyyrrryyy")
        ]

    def reset(self):
        if self.connected:
            traci.close()
            self.connected = False
            time.sleep(0.5)

        self._start_sumo()
        self.step_count = 0
        self.done = False

        traci.simulationStep()
        state = self._get_state()
        self.state_size = len(state)

        return state

    def _get_state(self):
        try:
            state = []
            lanes = traci.trafficlight.getControlledLanes(self.tls_id)

            # Берем только первые 4 полосы
            for lane in lanes[:4]:
                vehicle_count = traci.lane.getLastStepVehicleNumber(lane)
                vehicle_speed = traci.lane.getLastStepMeanSpeed(lane)
                waiting_time = traci.lane.getWaitingTime(lane)
                state.extend([vehicle_count, vehicle_speed, waiting_time])

            # Дополняем до 12 элементов если нужно
            while len(state) < 12:
                state.extend([0, 0, 0])

            state = np.array(state, dtype=np.float32)
            state[::3] = np.clip(state[::3] / 20.0, 0, 1)
            state[1::3] = np.clip(state[1::3] / 13.89, 0, 1)
            state[2::3] = np.clip(state[2::3] / 100.0, 0, 1)

            return state

        except Exception as e:
            return np.zeros(12, dtype=np.float32)

    def _get_reward(self):
        try:
            total_reward = 0
            lanes = traci.trafficlight.getControlledLanes(self.tls_id)

            for lane in lanes[:4]:
                waiting_time = traci.lane.getWaitingTime(lane)
                halted_vehicles = traci.lane.getLastStepHaltingNumber(lane)
                mean_speed = traci.lane.getLastStepMeanSpeed(lane)

                total_reward -= waiting_time * 0.1
                total_reward -= halted_vehicles * 0.5
                total_reward += mean_speed * 0.01

            return total_reward

        except Exception as e:
            return -10.0

    def step(self, action):
        try:
            self._set_phase(action)

            for _ in range(self.phase_duration):
                traci.simulationStep()
                self.step_count += 1

                if self.step_count >= self.max_steps:
                    self.done = True
                    break

            state = self._get_state()
            reward = self._get_reward()
            done = self.done

            return state, reward, done, {}

        except Exception as e:
            return self._get_state(), -10.0, True, {}

    def _set_phase(self, phase_index):
        if self.phases and 0 <= phase_index < len(self.phases):
            traci.trafficlight.setPhase(self.tls_id, phase_index)

    def get_action_space_size(self):
        return len(self.phases) if self.phases else 4

    def get_state_space_size(self):
        return self.state_size if self.state_size else 12

    def close(self):
        if self.connected:
            try:
                traci.close()
                self.connected = False
            except:
                pass