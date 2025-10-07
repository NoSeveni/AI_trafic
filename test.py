from sumo_evn import SumoEnvironment
from dqn_agent import DQNAgent
import numpy as np
import time


def test_trained_agent():
    """
    Тестирует обученную модель с визуализацией в SUMO-GUI.
    """
    print("Тестирование обученного агента...")

    try:
        # Создаём среду с графическим интерфейсом
        env = SumoEnvironment("simple.sumocfg", max_steps=1000, gui=True)
        state_size = env.get_state_space_size()
        action_size = env.get_action_space_size()

        # Создаём агента и загружаем обученные веса
        agent = DQNAgent(state_size, action_size)

        # Пытаемся загрузить сохраненную модель
        try:
            agent.load("final_model.keras")
            print("Обученная модель загружена")
        except:
            print("Не удалось загрузить обученную модель. Используем случайную стратегию.")

        agent.epsilon = 0.01  # Минимальное exploration для тестирования

        # Сбрасываем среду
        state = env.reset()
        total_reward = 0
        step_count = 0

        print("Начало тестирования. Закройте SUMO-GUI для завершения.")

        try:
            while step_count < 1000:  # Ограничиваем максимальное количество шагов
                # Агент выбирает действие
                action = agent.act(state)

                # Выполняем действие
                next_state, reward, done, _ = env.step(action)

                # Обновляем статистику
                total_reward += reward
                step_count += 1
                state = next_state

                # Выводим прогресс каждые 50 шагов
                if step_count % 10 == 0:
                    print(f"Шаг {step_count}, Текущая награда: {reward:.2f}, Общая награда: {total_reward:.2f}")

                if done:
                    break

        except KeyboardInterrupt:
            print("Тестирование прервано пользователем")

        finally:
            env.close()
            print(f"\nТестирование завершено!")
            print(f"Итоговые шаги: {step_count}")
            print(f"Итоговая награда: {total_reward:.2f}")

    except Exception as e:
        print(f"Ошибка при тестировании: {e}")


if __name__ == "__main__":
    test_trained_agent()