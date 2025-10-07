import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import deque
import random
import os


class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.998
        self.learning_rate = 0.001
        self.model = self._build_model()

        print(f"Создан агент с размером состояния: {state_size}, действий: {action_size}")

    def _build_model(self):
        model = keras.Sequential([
            keras.layers.Dense(64, input_dim=self.state_size, activation='relu'),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(self.action_size, activation='linear')
        ])

        model.compile(loss='mse', optimizer='adam')
        return model

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)

        state_reshaped = state.reshape([1, self.state_size])
        act_values = self.model.predict(state_reshaped, verbose=0)
        return np.argmax(act_values[0])

    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)
        states = np.array([x[0] for x in minibatch])
        targets = self.model.predict(states, verbose=0)

        for i, (state, action, reward, next_state, done) in enumerate(minibatch):
            if done:
                targets[i][action] = reward
            else:
                next_q = self.model.predict(next_state.reshape([1, self.state_size]), verbose=0)[0]
                targets[i][action] = reward + self.gamma * np.max(next_q)

        self.model.fit(states, targets, epochs=1, verbose=0, batch_size=batch_size)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def load(self, name):
        try:
            # Пробуем загрузить .keras файл
            if name.endswith('.keras'):
                self.model = keras.models.load_model(name)
            else:
                self.model = keras.models.load_model(name + '.keras')
            print(f"Модель загружена: {name}")
        except:
            print(f"Не удалось загрузить модель: {name}")

    def save(self, name):
        try:
            # Всегда сохраняем как .keras файл
            if not name.endswith('.keras'):
                name = name + '.keras'

            os.makedirs(os.path.dirname(name) if os.path.dirname(name) else '.', exist_ok=True)
            self.model.save(name)
            print(f"Модель сохранена: {name}")
        except Exception as e:
            print(f"Ошибка сохранения: {e}")