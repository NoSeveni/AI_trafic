from sumo_evn import SumoEnvironment
from dqn_agent import DQNAgent
import numpy as np
import os
import time


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sumo_config_path = os.path.join(current_dir, "simple.sumocfg")

    print("=" * 60)
    print("ОБУЧЕНИЕ СИСТЕМЫ УПРАВЛЕНИЯ СВЕТОФОРОМ")
    print("=" * 60)

    # ПАРАМЕТРЫ ОБУЧЕНИЯ
    MAX_STEPS_PER_EPISODE = 1000
    TOTAL_EPISODES = 10
    BATCH_SIZE = 32
    SAVE_INTERVAL = 1

    print(f"Параметры обучения:")
    print(f"  Эпизодов: {TOTAL_EPISODES}")
    print(f"  Шагов на эпизод: {MAX_STEPS_PER_EPISODE}")

    try:
        # Создаем среду SUMO
        print("\n1. Создание среды SUMO...")
        env = SumoEnvironment(sumo_config_path, max_steps=MAX_STEPS_PER_EPISODE, gui=False)

        state = env.reset()
        state_size = env.get_state_space_size()
        action_size = env.get_action_space_size()

        print(f"✓ Среда создана успешно!")
        print(f"  Размер состояния: {state_size}, Действий: {action_size}")

        # Создаем агента
        print("\n2. Создание DQN агента...")
        agent = DQNAgent(state_size, action_size)
        print("✓ Агент создан успешно!")

        # Статистика обучения
        episode_rewards = []
        best_reward = -float('inf')

        # Создаем папку для моделей
        models_dir = os.path.join(current_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        # ЦИКЛ ОБУЧЕНИЯ
        print("\n3. Начало обучения...")
        print("=" * 60)

        for episode in range(TOTAL_EPISODES):
            episode_start_time = time.time()

            state = env.reset()
            total_reward = 0
            episode_steps = 0

            while not env.done:
                action = agent.act(state)
                next_state, reward, done, _ = env.step(action)

                agent.remember(state, action, reward, next_state, done)
                total_reward += reward
                episode_steps += 1
                state = next_state

                if episode_steps % 20 == 0 and len(agent.memory) >= BATCH_SIZE:
                    agent.replay(batch_size=BATCH_SIZE)

                if done:
                    break

            # Обучаем в конце эпизода
            if len(agent.memory) >= BATCH_SIZE:
                agent.replay(batch_size=BATCH_SIZE)

            episode_rewards.append(total_reward)
            episode_time = time.time() - episode_start_time

            print(f"Эпизод {episode + 1:3d}/{TOTAL_EPISODES} | "
                  f"Шаги: {episode_steps:4d} | "
                  f"Награда: {total_reward:8.2f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Время: {episode_time:.1f}с")

            # Сохраняем лучшую модель
            if total_reward > best_reward:
                best_reward = total_reward
                best_model_path = os.path.join(models_dir, "best_model.keras")
                agent.save(best_model_path)
                print(f"  🏆 Новая лучшая модель!")

            # Сохраняем модель периодически
            if (episode + 1) % SAVE_INTERVAL == 0:
                model_path = os.path.join(models_dir, f"model_episode_{episode + 1}.keras")
                agent.save(model_path)

        # СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
        print("\n4. Сохранение результатов...")
        final_model_path = os.path.join(current_dir, "final_model.keras")
        agent.save(final_model_path)

        stats_path = os.path.join(models_dir, "training_stats.npy")
        np.save(stats_path, np.array(episode_rewards))

        # АНАЛИЗ РЕЗУЛЬТАТОВ
        print("\n" + "=" * 60)
        print("ОБУЧЕНИЕ ЗАВЕРШЕНО! 📊")
        print("=" * 60)
        print(f"Финальная статистика:")
        print(f"  Всего эпизодов: {len(episode_rewards)}")
        print(f"  Средняя награда: {np.mean(episode_rewards):.2f}")
        print(f"  Лучшая награда: {np.max(episode_rewards):.2f}")
        print(f"  Финальный epsilon: {agent.epsilon:.3f}")

        env.close()

    except Exception as e:
        print(f"\n❌ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()