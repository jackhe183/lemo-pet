"""
lemo-pet/main.py

Lemo 系统入口
--------------
把所有模块串起来，管理线程生命周期。

启动顺序：
  1. 串口桥接（SerialBridge）- 先尝试连接，失败了也继续
  2. 人脸感知线程（FaceTracker）
  3. 情绪引擎线程（EmotionEngine）
  4. MCP 服务器（pet_hardware_server）- 由 Hermes Agent 按需调用，
     不在这里直接启动（它是独立进程，通过 stdio 与 Hermes 通信）

线程之间的通信：
  face_tracker → 全局状态字典 → emotion_engine（单向，无锁读取）
  emotion_engine → on_state_change 回调 → serial_bridge.send()

运行方式：
  uv run python -m lemo_pet.main
  或  lemo（通过 pyproject.toml scripts 注册的命令）
"""

import signal
import sys
import time

from loguru import logger

from lemo_pet.emotion.emotion_engine import EmotionEngine, EmotionState, EmotionVector
from lemo_pet.hardware.serial_bridge import SerialBridge
from lemo_pet.perception.face_tracker import FaceTracker

# 状态 → 硬件动作映射（这里是最终决策层）
STATE_ACTION_MAP = {
    EmotionState.HAPPY:   ("sajiao",    "FACE_SMILE"),
    EmotionState.CURIOUS: ("look_around", "FACE_CURIOUS"),
    EmotionState.SLEEPY:  ("paxia",     "FACE_SLEEP"),
    EmotionState.PLAYFUL: ("sajiao",    "FACE_WINK"),
    EmotionState.IDLE:    ("lizheng",   "FACE_NEUTRAL"),
}

# 动作名 → STM32 串口指令
ACTION_MAP = {
    "lizheng":    "LIZHENG",
    "paxia":      "PAXIA",
    "sajiao":     "SAJIAO",
    "look_around": "SIGU",
    "yawn":       "HAQIAN",
    "stretch":    "SHENSHEN",
}


def make_state_change_handler(bridge: SerialBridge):
    """
    工厂函数：创建情绪状态变化的处理回调。
    
    闭包捕获 bridge，避免全局变量。
    这个回调在情绪引擎线程中被调用，操作是线程安全的
    （SerialBridge 的 send() 方法本身是线程安全的）。
    """
    def on_state_change(new_state: EmotionState, vector: EmotionVector) -> None:
        action_name, face_expr = STATE_ACTION_MAP.get(
            new_state, ("lizheng", "FACE_NEUTRAL")
        )
        stm32_cmd = ACTION_MAP.get(action_name, "LIZHENG")

        logger.info(f"状态 [{new_state.name}] → 动作 [{stm32_cmd}] + 表情 [{face_expr}]")

        # 先发表情（OLED 反应比肢体快，先切表情更自然）
        bridge.send(face_expr)
        time.sleep(0.05)  # 极短延迟，让两条串口命令不粘包
        bridge.send(stm32_cmd)

    return on_state_change


def main():
    logger.info("=== Lemo 启动 ===")

    # 1. 串口桥接
    bridge = SerialBridge()
    bridge.connect()  # 失败了也继续，降级运行

    # 2. 开机动作：立正
    bridge.send("LIZHENG")

    # 3. 人脸感知
    tracker = FaceTracker()
    tracker.start()

    # 4. 情绪引擎
    engine = EmotionEngine(on_state_change=make_state_change_handler(bridge))
    engine.start()

    logger.info("=== 所有模块已启动，Lemo 开始工作 ===")
    logger.info("提示：运行 'lemo-mcp' 命令启动 MCP 服务器，供 Hermes Agent 接入")

    # 优雅退出
    def shutdown(sig, frame):
        logger.info("收到退出信号，Lemo 准备睡觉...")
        engine.stop()
        tracker.stop()
        bridge.send("SHUIJIAO")
        time.sleep(1)
        bridge.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # 主线程保持运行
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
