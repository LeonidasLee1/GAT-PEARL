from __future__ import annotations

import time
from typing import Dict, List

import numpy as np


def _grow_ring(old: np.ndarray, new_cap: int, size: int, shape_tail) -> np.ndarray:
    new = np.zeros((new_cap, *shape_tail), dtype=old.dtype if old.size else np.float32)
    if size > 0 and old.shape[0] > 0:
        new[:size] = old[:size]
    return new


def _sample_indices(size: int, batch_size: int) -> np.ndarray:
    if batch_size <= size:
        return np.random.choice(size, size=batch_size, replace=False)
    return np.random.randint(0, size, batch_size)


def evict_lru_task_buffers(buf, max_task_buffers: int) -> List[int]:
    evicted: List[int] = []
    while len(buf.task_buffers) > max_task_buffers:
        victim = min(buf.task_buffers, key=lambda t: buf.task_buffers[t]._last_write)
        del buf.task_buffers[victim]
        evicted.append(victim)
    return evicted


class MultiTaskReplayBuffer:
    def __init__(
        self,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        tasks: List[int],
        max_size: int,
        buffer_use_gat: bool = False,
        initial_capacity: int = 16,
    ) -> None:
        self.obs_h = obs_h
        self.obs_w = obs_w
        self.action_dim = action_dim
        self.max_size = max(1, int(max_size))
        self._buffer_use_gat = bool(buffer_use_gat)
        self._initial_capacity = max(1, min(int(initial_capacity), self.max_size))

        self.task_buffers: Dict[int, object] = {}
        for i in tasks:
            self.task_buffers[i] = (
                GATReplayBuffer(
                    obs_h,
                    obs_w,
                    action_dim,
                    self.max_size,
                    initial_capacity=self._initial_capacity,
                )
                if buffer_use_gat
                else SimpleReplayBuffer(
                    obs_h,
                    obs_w,
                    action_dim,
                    self.max_size,
                    initial_capacity=self._initial_capacity,
                )
            )

    def _new_sub_buffer(self):
        if self._buffer_use_gat:
            return GATReplayBuffer(
                self.obs_h,
                self.obs_w,
                self.action_dim,
                self.max_size,
                initial_capacity=self._initial_capacity,
            )
        return SimpleReplayBuffer(
            self.obs_h,
            self.obs_w,
            self.action_dim,
            self.max_size,
            initial_capacity=self._initial_capacity,
        )

    def add_task_if_missing(self, task_id: int) -> None:
        if task_id not in self.task_buffers:
            self.task_buffers[task_id] = self._new_sub_buffer()

    def add_trajs_multiagent(self, task: int, trajs: List[Dict[str, np.ndarray]], area_index) -> None:
        for traj in trajs:
            self.task_buffers[task].add_traj_multiagent(traj, area_index)

    def sample_batch(self, task: int, batch_size: int) -> Dict[str, np.ndarray]:
        return self.task_buffers[task].sample(batch_size)

    def add_sample(
        self,
        task: int,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
    ) -> None:
        sub_buffer = self.task_buffers[task]
        sub_buffer.add(obs, action, reward, next_obs, done)


class SharedGraphEncoderStore:
    def __init__(
        self,
        n_areas: int,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        max_size: int,
        initial_capacity: int = 16,
    ) -> None:
        self.n_areas = int(n_areas)
        self.obs_h = int(obs_h)
        self.obs_w = int(obs_w)
        self.action_dim = int(action_dim)
        self.max_size = max(1, int(max_size))
        self._initial_capacity = max(1, min(int(initial_capacity), self.max_size))
        self.task_buffers: Dict[int, "SharedGraphEncoderTaskBuffer"] = {}

    def add_task_if_missing(self, task_id: int) -> None:
        if task_id not in self.task_buffers:
            self.task_buffers[task_id] = SharedGraphEncoderTaskBuffer(
                n_areas=self.n_areas,
                obs_h=self.obs_h,
                obs_w=self.obs_w,
                action_dim=self.action_dim,
                max_size=self.max_size,
                initial_capacity=self._initial_capacity,
            )

    def add_traj(self, task_id: int, traj: Dict[str, np.ndarray]) -> None:
        self.add_task_if_missing(task_id)
        self.task_buffers[task_id].add_traj(traj)

    def add_trajs(self, task_id: int, trajs: List[Dict[str, np.ndarray]]) -> None:
        self.add_task_if_missing(task_id)
        buf = self.task_buffers[task_id]
        for traj in trajs:
            buf.add_traj(traj)

    def sample_area(self, task_id: int, area_index: int, batch_size: int) -> Dict[str, np.ndarray]:
        return self.task_buffers[task_id].sample_area(area_index, batch_size)

    def size(self, task_id: int) -> int:
        if task_id not in self.task_buffers:
            return 0
        return int(self.task_buffers[task_id]._size)


class SharedGraphEncoderTaskBuffer:
    def __init__(
        self,
        n_areas: int,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        max_size: int,
        *,
        initial_capacity: int = 16,
    ) -> None:
        self.n_areas = int(n_areas)
        self.obs_h = int(obs_h)
        self.obs_w = int(obs_w)
        self.action_dim = int(action_dim)
        self._max_size = max(1, int(max_size))
        self._initial_capacity = max(1, min(int(initial_capacity), self._max_size))
        self._capacity = 0
        self._size = 0
        self._ring_pos = 0
        self._last_write = 0.0
        self._cur_obs = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._actions = np.zeros((0, self.n_areas, self.action_dim), dtype=np.float32)
        self._rewards = np.zeros((0, self.n_areas, 1), dtype=np.float32)

    def _reallocate(self, new_cap: int) -> None:
        new_cap = max(int(new_cap), self._size, 1)
        new_cap = min(new_cap, self._max_size)
        self._cur_obs = _grow_ring(self._cur_obs, new_cap, self._size, (self.obs_h, self.obs_w))
        self._actions = _grow_ring(self._actions, new_cap, self._size, (self.n_areas, self.action_dim))
        self._rewards = _grow_ring(self._rewards, new_cap, self._size, (self.n_areas, 1))
        self._capacity = new_cap

    def _ensure_space_linear(self) -> None:
        if self._size < self._capacity:
            return
        if self._capacity == 0:
            self._reallocate(self._initial_capacity)
            return
        if self._size < self._max_size:
            nxt = min(max(self._capacity * 2, self._size + 1), self._max_size)
            self._reallocate(nxt)

    def add_step(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        self._last_write = time.time()
        if self._size < self._max_size:
            self._ensure_space_linear()
            dst = self._size
            self._cur_obs[dst] = obs
            self._actions[dst] = actions
            self._rewards[dst] = rewards
            self._size += 1
            if self._size == self._max_size:
                self._ring_pos = 0
            return
        if self._capacity < self._max_size:
            self._reallocate(self._max_size)
        dst = self._ring_pos
        self._cur_obs[dst] = obs
        self._actions[dst] = actions
        self._rewards[dst] = rewards
        self._ring_pos = (self._ring_pos + 1) % self._max_size

    def add_traj(self, traj: Dict[str, np.ndarray]) -> None:
        obs_seq = np.asarray(traj["cur_obs"][0], dtype=np.float32)
        n_steps = int(obs_seq.shape[0])
        actions = np.asarray(traj["actions"], dtype=np.float32).reshape(
            self.n_areas, n_steps, self.action_dim
        )
        rewards = np.asarray(traj["rewards"], dtype=np.float32).reshape(self.n_areas, n_steps, 1)
        for t in range(n_steps):
            self.add_step(obs_seq[t], actions[:, t], rewards[:, t])

    def sample_area(self, area_index: int, batch_size: int) -> Dict[str, np.ndarray]:
        if self._size <= 0:
            raise ValueError("SharedGraphEncoderTaskBuffer.sample_area called on empty buffer")
        indices = _sample_indices(self._size, batch_size)
        return dict(
            cur_obs=self._cur_obs[indices],
            actions=self._actions[indices, area_index],
            rewards=self._rewards[indices, area_index],
        )


class GATReplayBuffer:
    def __init__(
        self,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        max_size: int,
        *,
        initial_capacity: int = 16,
    ) -> None:
        self.obs_h = int(obs_h)
        self.obs_w = int(obs_w)
        self.action_dim = int(action_dim)
        self._max_size = max(1, int(max_size))
        ic = max(1, min(int(initial_capacity), self._max_size))
        self._initial_capacity = ic

        self._capacity = 0
        self._size = 0
        self._ring_pos = 0

        self._cur_obs: np.ndarray = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._actions: np.ndarray = np.zeros((0, self.action_dim), dtype=np.float32)
        self._rewards: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self._next_obs: np.ndarray = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._dones: np.ndarray = np.zeros((0, 1), dtype=np.uint8)
        self._adj: np.ndarray = np.zeros((0, self.obs_h, self.obs_h), dtype=np.float32)
        self._next_adj: np.ndarray = np.zeros((0, self.obs_h, self.obs_h), dtype=np.float32)
        self._last_write: float = 0.0

    def __len__(self) -> int:
        return self._size

    def _reallocate(self, new_cap: int) -> None:
        new_cap = max(int(new_cap), self._size, 1)
        new_cap = min(new_cap, self._max_size)

        def grow(old: np.ndarray, shape_tail) -> np.ndarray:
            new = np.zeros((new_cap, *shape_tail), dtype=old.dtype if old.size else np.float32)
            if self._size > 0 and old.shape[0] > 0:
                new[: self._size] = old[: self._size]
            return new

        self._cur_obs = grow(self._cur_obs, (self.obs_h, self.obs_w))
        self._actions = grow(self._actions, (self.action_dim,))
        self._rewards = grow(self._rewards, (1,))
        self._next_obs = grow(self._next_obs, (self.obs_h, self.obs_w))
        self._dones = grow(self._dones, (1,))
        self._adj = grow(self._adj, (self.obs_h, self.obs_h))
        self._next_adj = grow(self._next_adj, (self.obs_h, self.obs_h))
        self._capacity = new_cap

    def _ensure_space_linear(self) -> None:
        if self._size < self._capacity:
            return
        if self._capacity == 0:
            self._reallocate(self._initial_capacity)
            return
        if self._size < self._max_size:
            nxt = min(max(self._capacity * 2, self._size + 1), self._max_size)
            self._reallocate(nxt)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
        adj: np.ndarray,
        next_adj: np.ndarray,
    ) -> int:
        self._last_write = time.time()
        if self._size < self._max_size:
            self._ensure_space_linear()
            dst = self._size
            self._cur_obs[dst] = obs
            self._actions[dst] = action
            self._rewards[dst] = reward
            self._next_obs[dst] = next_obs
            self._dones[dst] = done
            self._adj[dst] = adj
            self._next_adj[dst] = next_adj
            self._size += 1
            if self._size == self._max_size:
                self._ring_pos = 0
            return dst

        if self._capacity < self._max_size:
            self._reallocate(self._max_size)
        dst = self._ring_pos
        self._cur_obs[dst] = obs
        self._actions[dst] = action
        self._rewards[dst] = reward
        self._next_obs[dst] = next_obs
        self._dones[dst] = done
        self._adj[dst] = adj
        self._next_adj[dst] = next_adj
        self._ring_pos = (self._ring_pos + 1) % self._max_size
        return dst

    def add_traj(self, traj: Dict[str, np.ndarray]) -> None:
        for (obs, action, reward, next_obs, done, adj, next_adj) in zip(
            traj["cur_obs"],
            traj["actions"],
            traj["rewards"],
            traj["next_obs"],
            traj["dones"],
            traj["adj"],
            traj["next_adj"],
        ):
            self.add(obs, action, reward, next_obs, done, adj, next_adj)

    def add_traj_multiagent(self, traj: Dict[str, np.ndarray], area_index: int) -> List[int]:
        dsts: List[int] = []
        for (obs, action, reward, next_obs, done, adj, next_adj) in zip(
            traj["cur_obs"][area_index],
            traj["actions"][area_index],
            traj["rewards"][area_index],
            traj["next_obs"][area_index],
            traj["dones"][area_index],
            traj["adj"][area_index],
            traj["next_adj"][area_index],
        ):
            dsts.append(self.add(obs, action, reward, next_obs, done, adj, next_adj))
        return dsts

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self._size <= 0:
            raise ValueError("GATReplayBuffer.sample called on empty buffer")
        indices = np.random.randint(0, self._size, batch_size)
        return dict(
            cur_obs=self._cur_obs[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_obs=self._next_obs[indices],
            dones=self._dones[indices],
            adj=self._adj[indices],
            next_adj=self._next_adj[indices],
        )


class SharedGraphReplayBuffer:
    def __init__(
        self,
        n_areas: int,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        max_size: int,
        *,
        initial_capacity: int = 16,
    ) -> None:
        self.n_areas = int(n_areas)
        self.obs_h = int(obs_h)
        self.obs_w = int(obs_w)
        self.action_dim = int(action_dim)
        self._max_size = max(1, int(max_size))
        self._initial_capacity = max(1, min(int(initial_capacity), self._max_size))
        self._capacity = 0
        self._size = 0
        self._ring_pos = 0
        self._last_write: float = 0.0

        self._cur_obs: np.ndarray = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._next_obs: np.ndarray = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._adj: np.ndarray = np.zeros((0, self.obs_h, self.obs_h), dtype=np.float32)
        self._next_adj: np.ndarray = np.zeros((0, self.obs_h, self.obs_h), dtype=np.float32)
        self._dones: np.ndarray = np.zeros((0, 1), dtype=np.uint8)
        self._actions: np.ndarray = np.zeros((0, self.n_areas, self.action_dim), dtype=np.float32)
        self._rewards: np.ndarray = np.zeros((0, self.n_areas, 1), dtype=np.float32)

    def __len__(self) -> int:
        return self._size

    def _reallocate(self, new_cap: int) -> None:
        new_cap = max(int(new_cap), self._size, 1)
        new_cap = min(new_cap, self._max_size)

        def grow(old: np.ndarray, shape_tail) -> np.ndarray:
            new = np.zeros((new_cap, *shape_tail), dtype=old.dtype if old.size else np.float32)
            if self._size > 0 and old.shape[0] > 0:
                new[: self._size] = old[: self._size]
            return new

        self._cur_obs = grow(self._cur_obs, (self.obs_h, self.obs_w))
        self._next_obs = grow(self._next_obs, (self.obs_h, self.obs_w))
        self._adj = grow(self._adj, (self.obs_h, self.obs_h))
        self._next_adj = grow(self._next_adj, (self.obs_h, self.obs_h))
        self._dones = grow(self._dones, (1,))
        self._actions = grow(self._actions, (self.n_areas, self.action_dim))
        self._rewards = grow(self._rewards, (self.n_areas, 1))
        self._capacity = new_cap

    def _ensure_space_linear(self) -> None:
        if self._size < self._capacity:
            return
        if self._capacity == 0:
            self._reallocate(self._initial_capacity)
            return
        if self._size < self._max_size:
            nxt = min(max(self._capacity * 2, self._size + 1), self._max_size)
            self._reallocate(nxt)

    def add_step_all_areas(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
        adj: np.ndarray,
        next_adj: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        self._last_write = time.time()
        if self._size < self._max_size:
            self._ensure_space_linear()
            dst = self._size
            self._cur_obs[dst] = obs
            self._next_obs[dst] = next_obs
            self._adj[dst] = adj
            self._next_adj[dst] = next_adj
            self._dones[dst] = done
            self._actions[dst] = actions
            self._rewards[dst] = rewards
            self._size += 1
            if self._size == self._max_size:
                self._ring_pos = 0
            return
        if self._capacity < self._max_size:
            self._reallocate(self._max_size)
        dst = self._ring_pos
        self._cur_obs[dst] = obs
        self._next_obs[dst] = next_obs
        self._adj[dst] = adj
        self._next_adj[dst] = next_adj
        self._dones[dst] = done
        self._actions[dst] = actions
        self._rewards[dst] = rewards
        self._ring_pos = (self._ring_pos + 1) % self._max_size

    def add_traj_all_areas(self, traj: Dict[str, np.ndarray]) -> None:
        n_steps = len(traj["cur_obs"][0])
        for t in range(n_steps):
            self.add_step_all_areas(
                obs=traj["cur_obs"][0][t],
                next_obs=traj["next_obs"][0][t],
                done=traj["dones"][0][t],
                adj=traj["adj"][0][t],
                next_adj=traj["next_adj"][0][t],
                actions=np.asarray(
                    [traj["actions"][ai][t] for ai in range(self.n_areas)], dtype=np.float32
                ),
                rewards=np.asarray(
                    [np.asarray(traj["rewards"][ai][t]).reshape(-1)[0] for ai in range(self.n_areas)],
                    dtype=np.float32,
                ).reshape(self.n_areas, 1),
            )

    def add_traj_multiagent(self, traj: Dict[str, np.ndarray], area_index: int) -> None:
        for t in range(len(traj["cur_obs"][area_index])):
            self.add_step_all_areas(
                obs=traj["cur_obs"][area_index][t],
                next_obs=traj["next_obs"][area_index][t],
                done=traj["dones"][area_index][t],
                adj=traj["adj"][area_index][t],
                next_adj=traj["next_adj"][area_index][t],
                actions=np.asarray(
                    [traj["actions"][ai][t] if ai == area_index else np.zeros(self.action_dim)
                     for ai in range(self.n_areas)], dtype=np.float32
                ),
                rewards=np.asarray(
                    [traj["rewards"][ai][t] if ai == area_index else 0.0
                     for ai in range(self.n_areas)], dtype=np.float32
                ).reshape(self.n_areas, 1),
            )

    def sample(self, batch_size: int, area_index: int = 0) -> Dict[str, np.ndarray]:
        if self._size <= 0:
            raise ValueError("SharedGraphReplayBuffer.sample called on empty buffer")
        indices = _sample_indices(self._size, batch_size)
        return dict(
            cur_obs=self._cur_obs[indices],
            actions=self._actions[indices, area_index],
            rewards=self._rewards[indices, area_index],
            next_obs=self._next_obs[indices],
            dones=self._dones[indices],
            adj=self._adj[indices],
            next_adj=self._next_adj[indices],
        )

    def add_traj(self, traj: Dict[str, np.ndarray]) -> None:
        self.add_traj_multiagent(traj, area_index=0)


class MultiTaskSharedGraphReplayBuffer:
    def __init__(
        self,
        n_areas: int,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        tasks: List[int],
        max_size: int,
        initial_capacity: int = 16,
    ) -> None:
        self.n_areas = int(n_areas)
        self.obs_h = int(obs_h)
        self.obs_w = int(obs_w)
        self.action_dim = int(action_dim)
        self.max_size = max(1, int(max_size))
        self._initial_capacity = max(1, min(int(initial_capacity), self.max_size))
        self.task_buffers: Dict[int, SharedGraphReplayBuffer] = {}
        for i in tasks:
            self.task_buffers[i] = self._new_sub_buffer()

    def _new_sub_buffer(self) -> SharedGraphReplayBuffer:
        return SharedGraphReplayBuffer(
            n_areas=self.n_areas,
            obs_h=self.obs_h,
            obs_w=self.obs_w,
            action_dim=self.action_dim,
            max_size=self.max_size,
            initial_capacity=self._initial_capacity,
        )

    def add_task_if_missing(self, task_id: int) -> None:
        if task_id not in self.task_buffers:
            self.task_buffers[task_id] = self._new_sub_buffer()

    def add_trajs_all_areas(self, task: int, trajs: List[Dict[str, np.ndarray]]) -> None:
        self.add_task_if_missing(task)
        for traj in trajs:
            self.task_buffers[task].add_traj_all_areas(traj)

    def sample_batch(self, task: int, batch_size: int, area_index: int = 0) -> Dict[str, np.ndarray]:
        return self.task_buffers[task].sample(batch_size, area_index=area_index)


class SimpleReplayBuffer:
    def __init__(
        self,
        obs_h: int,
        obs_w: int,
        action_dim: int,
        max_size: int,
        *,
        initial_capacity: int = 16,
    ) -> None:
        self.obs_h = int(obs_h)
        self.obs_w = int(obs_w)
        self.action_dim = int(action_dim)
        self._max_size = max(1, int(max_size))
        ic = max(1, min(int(initial_capacity), self._max_size))
        self._initial_capacity = ic

        self._capacity = 0
        self._size = 0
        self._ring_pos = 0
        self._last_write: float = 0.0

        self._cur_obs = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._actions = np.zeros((0, self.action_dim), dtype=np.float32)
        self._rewards = np.zeros((0, 1), dtype=np.float32)
        self._next_obs = np.zeros((0, self.obs_h, self.obs_w), dtype=np.float32)
        self._dones = np.zeros((0, 1), dtype=np.uint8)

    def __len__(self) -> int:
        return self._size

    def _reallocate(self, new_cap: int) -> None:
        new_cap = max(int(new_cap), self._size, 1)
        new_cap = min(new_cap, self._max_size)

        def grow(old: np.ndarray, shape_tail) -> np.ndarray:
            new = np.zeros((new_cap, *shape_tail), dtype=old.dtype if old.size else np.float32)
            if self._size > 0 and old.shape[0] > 0:
                new[: self._size] = old[: self._size]
            return new

        self._cur_obs = grow(self._cur_obs, (self.obs_h, self.obs_w))
        self._actions = grow(self._actions, (self.action_dim,))
        self._rewards = grow(self._rewards, (1,))
        self._next_obs = grow(self._next_obs, (self.obs_h, self.obs_w))
        self._dones = grow(self._dones, (1,))
        self._capacity = new_cap

    def _ensure_space_linear(self) -> None:
        if self._size < self._capacity:
            return
        if self._capacity == 0:
            self._reallocate(self._initial_capacity)
            return
        if self._size < self._max_size:
            nxt = min(max(self._capacity * 2, self._size + 1), self._max_size)
            self._reallocate(nxt)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
    ) -> None:
        self._last_write = time.time()
        if self._size < self._max_size:
            self._ensure_space_linear()
            dst = self._size
            self._cur_obs[dst] = obs
            self._actions[dst] = action
            self._rewards[dst] = reward
            self._next_obs[dst] = next_obs
            self._dones[dst] = done
            self._size += 1
            if self._size == self._max_size:
                self._ring_pos = 0
            return

        if self._capacity < self._max_size:
            self._reallocate(self._max_size)
        dst = self._ring_pos
        self._cur_obs[dst] = obs
        self._actions[dst] = action
        self._rewards[dst] = reward
        self._next_obs[dst] = next_obs
        self._dones[dst] = done
        self._ring_pos = (self._ring_pos + 1) % self._max_size

    def add_traj(self, traj: Dict[str, np.ndarray]) -> None:
        for (obs, action, reward, next_obs, done) in zip(
            traj["cur_obs"],
            traj["actions"],
            traj["rewards"],
            traj["next_obs"],
            traj["dones"],
        ):
            self.add(obs, action, reward, next_obs, done)

    def add_traj_multiagent(self, traj: Dict[str, np.ndarray], area_index: int) -> None:
        for (obs, action, reward, next_obs, done) in zip(
            traj["cur_obs"][area_index],
            traj["actions"][area_index],
            traj["rewards"][area_index],
            traj["next_obs"][area_index],
            traj["dones"][area_index],
        ):
            self.add(obs, action, reward, next_obs, done)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self._size <= 0:
            raise ValueError("SimpleReplayBuffer.sample called on empty buffer")
        indices = _sample_indices(self._size, batch_size)
        return dict(
            cur_obs=self._cur_obs[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_obs=self._next_obs[indices],
            dones=self._dones[indices],
        )
