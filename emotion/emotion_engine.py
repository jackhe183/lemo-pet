"""
lemo-pet/emotion/emotion_engine.py

情绪引擎（核心中间层）
-----------------------
这是让 Lemo 从"程序"变成"宠物"最关键的一层。

核心思想：情绪有惯性（Emotional Inertia）
  - 传统 if/else：检测到笑脸 → 立刻发 SAJIAO → 笑脸消失 → 立刻发 LIZHENG
    这就是"电灯开关"——像程序，不像生物。
  
  - 情绪引擎：笑脸 → valence 目标值升到 +0.8 → 当前值以 α=0.05 慢慢漂移上去
    笑脸消失 → 目标值回落到 0 → 当前值慢慢漂移下来
    漂移过程中，情绪值还在高位 → 动作仍然是开心的 → 这就是"余韵"

架构：
  1. 感知层（face_tracker.py）持续更新全局感知状态
  2. 情绪引擎（本文件）每 100ms 读取感知状态，更新情绪向量
  3. 情绪向量变化触发状态机转换
  4. 状态机转换通过 MCP 调用硬件工具

情绪空间（Valence × Arousal，源自心理学 Circumplex Model）：
  valence: -1.0（极度消极）到 +1.0（极度积极）
  arousal:  0.0（极度低沉）到  1.0（极度兴奋）

状态机中的5种情绪状态：
  IDLE     → 空闲，等待事件（低 arousal，中性 valence）
  HAPPY    → 开心（高 valence，高 arousal）触发：检测到笑脸
  CURIOUS  → 好奇（中性 valence，中 arousal）触发：出现人脸但不笑
  SLEEPY   → 困倦（低 valence，低 arousal）触发：长时间无事件
  PLAYFUL  → 撒娇（高 valence，极高 arousal）触发：触摸传感器
"""

import asyncio
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from dotenv import load_dotenv
from loguru import logger

from lemo_pet.perception.face_tracker import FacePerceptionState, get_current_state

load_dotenv()


# ─── 情绪状态枚举 ────────────────────────────────────────────────────────
class EmotionState(Enum):
    IDLE    = auto()
    HAPPY   = auto()
    CURIOUS = auto()
    SLEEPY  = auto()
    PLAYFUL = auto()


# ─── 情绪向量快照 ────────────────────────────────────────────────────────
@dataclass
class EmotionVector:
    valence: float = 0.0    # 情感效价：-1（消极）~ +1（积极）
    arousal: float = 0.3    # 激活程度： 0（低沉）~  1（兴奋）
    state: EmotionState = EmotionState.IDLE
    timestamp: float = field(default_factory=time.time)


# ─── 情绪引擎 ────────────────────────────────────────────────────────────
class EmotionEngine:
    """
    情绪引擎：融合感知信号，维护情绪向量，驱动状态机。
    
    在独立线程中每 TICK_INTERVAL 秒运行一次 tick()。
    状态转换时通过回调函数通知调用方（解耦，不直接操作串口）。
    """

    # 惯性系数：每次 tick，当前值向目标值移动 alpha 的比例
    # 越小 = 情绪变化越慢，余韵越长
    ALPHA = float(os.getenv("EMOTION_ALPHA", "0.05"))
    TICK_INTERVAL = 0.1  # 100ms 一次 tick

    # 状态超时：在某状态停留超过此时长后，自动退回 IDLE
    STATE_TIMEOUT: dict[EmotionState, float] = {
        EmotionState.HAPPY:   20.0,   # 开心持续 20 秒后退回
        EmotionState.CURIOUS: 15.0,
        EmotionState.SLEEPY:  float("inf"),  # 困倦不自动退出，等有事件
        EmotionState.PLAYFUL: 10.0,
        EmotionState.IDLE:    float("inf"),
    }

    # 进入困倦状态所需的无事件时间（秒）
    SLEEPY_THRESHOLD_SEC = 300.0  # 5 分钟没人

    # 防抖：状态切换后多少秒内不再切换（避免闪烁）
    TRANSITION_DEBOUNCE_SEC = 3.0

    def __init__(
        self,
        on_state_change: Optional[Callable[[EmotionState, EmotionVector], None]] = None,
    ) -> None:
        """
        Args:
            on_state_change: 状态机转换时的回调，参数为新状态和当前情绪向量。
                             调用方在这里发 MCP 工具调用。
        """
        self.on_state_change = on_state_change
        self._vector = EmotionVector()
        self._state_entered_at: float = time.time()
        self._last_transition_at: float = 0.0
        self._last_face_seen_at: float = 0.0
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # 目标情绪向量（感知层写入，引擎向它漂移）
        self._target_valence: float = 0.0
        self._target_arousal: float = 0.3

    @property
    def current(self) -> EmotionVector:
        """获取当前情绪向量快照。"""
        return EmotionVector(
            valence=self._vector.valence,
            arousal=self._vector.arousal,
            state=self._vector.state,
        )

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("情绪引擎已启动")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def notify_touch(self) -> None:
        """触摸传感器触发时调用（外部注入感知信号）。"""
        logger.info("感知：触摸事件")
        self._target_valence = 0.9
        self._target_arousal = 0.9
        self._try_transition(EmotionState.PLAYFUL)

    def _run_loop(self) -> None:
        """情绪引擎主循环，每 TICK_INTERVAL 秒运行一次。"""
        while self._running:
            self._tick()
            time.sleep(self.TICK_INTERVAL)

    def _tick(self) -> None:
        """单次 tick：更新目标情绪，漂移当前向量，检查状态转换。"""
        perception = get_current_state()
        self._update_target_from_perception(perception)
        self._drift_toward_target()
        self._check_state_transitions(perception)

    def _update_target_from_perception(self, perception: FacePerceptionState) -> None:
        """
        根据感知状态，更新目标情绪向量。
        
        这里决定了"感知信号如何影响情绪"的映射关系，
        是整个系统中最需要根据实际体验调整的地方。
        """
        now = time.time()

        if perception.face_detected:
            self._last_face_seen_at = now

            if perception.is_smiling:
                # 笑脸：高兴快乐
                self._target_valence = 0.8
                self._target_arousal = 0.7
            else:
                # 有脸但不笑：好奇注视
                self._target_valence = 0.2
                self._target_arousal = 0.5
        else:
            # 没有人脸：向平静/困倦方向漂移
            time_since_face = now - self._last_face_seen_at
            if time_since_face > self.SLEEPY_THRESHOLD_SEC:
                # 长时间没人：很困了
                self._target_valence = -0.1
                self._target_arousal = 0.1
            else:
                # 刚刚没人：回到中性
                self._target_valence = 0.0
                self._target_arousal = 0.3

    def _drift_toward_target(self) -> None:
        """
        指数移动平均漂移。
        
        公式：current = current + α × (target - current)
        这就是"情绪惯性"的核心实现。α 越小，
        情绪变化越慢，看起来越"有感情"。
        """
        alpha = self.ALPHA
        self._vector.valence += alpha * (self._target_valence - self._vector.valence)
        self._vector.arousal += alpha * (self._target_arousal - self._vector.arousal)
        # 钳位到合法范围
        self._vector.valence = max(-1.0, min(1.0, self._vector.valence))
        self._vector.arousal = max(0.0, min(1.0, self._vector.arousal))

    def _check_state_transitions(self, perception: FacePerceptionState) -> None:
        """
        检查是否需要切换情绪状态。
        
        转换规则：
          有笑脸                     → HAPPY
          有人脸（不笑）+ 当前非 HAPPY → CURIOUS
          5 分钟无人脸               → SLEEPY
          状态超时                   → IDLE
          其他情况                   → 保持当前状态
        """
        now = time.time()
        current_state = self._vector.state
        time_in_state = now - self._state_entered_at
        time_since_face = now - self._last_face_seen_at if self._last_face_seen_at > 0 else float("inf")

        # 状态超时：自动退回 IDLE
        timeout = self.STATE_TIMEOUT.get(current_state, 30.0)
        if time_in_state > timeout and current_state != EmotionState.IDLE:
            self._try_transition(EmotionState.IDLE)
            return

        # 根据感知信号触发转换
        if perception.face_detected and perception.is_smiling:
            if current_state != EmotionState.HAPPY:
                self._try_transition(EmotionState.HAPPY)
        elif perception.face_detected and not perception.is_smiling:
            if current_state not in (EmotionState.HAPPY, EmotionState.CURIOUS):
                self._try_transition(EmotionState.CURIOUS)
        elif time_since_face > self.SLEEPY_THRESHOLD_SEC:
            if current_state != EmotionState.SLEEPY:
                self._try_transition(EmotionState.SLEEPY)
        elif not perception.face_detected and current_state not in (
            EmotionState.IDLE, EmotionState.SLEEPY
        ):
            # 人脸消失但还没到困倦门槛 → 回 IDLE
            self._try_transition(EmotionState.IDLE)

    def _try_transition(self, new_state: EmotionState) -> None:
        """
        尝试进行状态转换，带防抖。
        
        防抖避免在边界条件下（如检测值在阈值附近抖动）
        频繁触发状态切换，引发动作不停执行的"抽搐"现象。
        """
        now = time.time()
        if now - self._last_transition_at < self.TRANSITION_DEBOUNCE_SEC:
            return  # 防抖冷却中
        if new_state == self._vector.state:
            return  # 没有变化

        old_state = self._vector.state
        self._vector.state = new_state
        self._state_entered_at = now
        self._last_transition_at = now

        logger.info(
            f"情绪转换: {old_state.name} → {new_state.name} "
            f"(v={self._vector.valence:.2f}, a={self._vector.arousal:.2f})"
        )

        # 通知调用方，让它决定触发什么硬件动作
        if self.on_state_change:
            self.on_state_change(new_state, self.current)
