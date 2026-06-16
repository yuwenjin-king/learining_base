"""
Day 12 - Agent 通信协议：消息格式、状态共享、任务委托

学习目标：
- 为多 Agent 系统定义统一的消息协议。
- 理解状态共享和任务委托在多 Agent 系统中的重要性。
"""

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Literal


@dataclass
class AgentMessage:
    """多 Agent 之间传递的标准消息。"""

    sender: str
    receiver: str
    msg_type: Literal["task", "result", "review", "broadcast"]
    content: str
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "AgentMessage":
        return cls(**data)


class MessageBus:
    """简单的消息总线，用于 Agent 之间的通信。"""

    def __init__(self):
        self.messages: list[AgentMessage] = []

    def send(self, msg: AgentMessage):
        self.messages.append(msg)
        print(f"[{msg.msg_type}] {msg.sender} -> {msg.receiver}: {msg.content[:40]}...")

    def get_for(self, receiver: str) -> list[AgentMessage]:
        return [m for m in self.messages if m.receiver == receiver]


class BaseAgent:
    def __init__(self, name: str, bus: MessageBus):
        self.name = name
        self.bus = bus

    def receive(self) -> list[AgentMessage]:
        return self.bus.get_for(self.name)

    def send(self, receiver: str, msg_type: str, content: str, metadata: dict = None):
        msg = AgentMessage(
            sender=self.name,
            receiver=receiver,
            msg_type=msg_type,
            content=content,
            metadata=metadata or {},
        )
        self.bus.send(msg)


class WorkerAgent(BaseAgent):
    def run(self):
        for msg in self.receive():
            if msg.msg_type == "task":
                result = f"已完成任务：{msg.content}"
                self.send(msg.sender, "result", result, {"task_id": msg.task_id})


class SupervisorAgent(BaseAgent):
    def delegate(self, task: str, workers: list[str]):
        print(f"Supervisor 分配任务：{task}\n")
        for worker in workers:
            self.send(worker, "task", task)


def main():
    bus = MessageBus()
    supervisor = SupervisorAgent("Supervisor", bus)
    worker_a = WorkerAgent("Worker-A", bus)
    worker_b = WorkerAgent("Worker-B", bus)

    supervisor.delegate("分析本周销售数据", ["Worker-A", "Worker-B"])

    print("\nWorker-A 处理消息...")
    worker_a.run()

    print("\nWorker-B 处理消息...")
    worker_b.run()

    print("\nSupervisor 收到的结果：")
    for msg in supervisor.receive():
        print(f"  {msg.sender}: {msg.content}")


if __name__ == "__main__":
    main()
