# agent-trace-lab

一个能回放每一步的多智能体编排器。把一次运行拆成状态图，每个节点调了什么工具、参数是什么、花了多久，全部落成 json。

没用 LangChain / LangGraph，纯标准库写的（300 行核心）。因为要的 trace 粒度比现成框架细。

## 它能做什么

- **用 json 描述流程**：节点和边写在配置里，换配置就是换场景（金融 / 医疗 / 科研三份）
- **工具调用前后都校验**：参数按 schema 检查，缺字段直接返回结构化错误，模型可以自己补
- **输出核对**：结论里的数字必须能在工具返回里找到原值，引用必须指向真实条目
- **证据不够就拒答**：三个硬触发（无检索结果 / 全低相关 / 超出工具范围）

## 跑了什么

```bash
python -m agentops.demo --skin medical     # 走一遍流程，打印每步
python -m agentops.eval --skin all         # 10 条任务，出指标表
python -m pytest                           # 30 个用例
```

![终端](assets/terminal.png)

## 用什么搭的

Python 3.11 标准库（json / dataclasses / argparse）、自己写的 schema 校验、pytest。
没有数据库，trace 直接写文件。

## 怎么建图

```python
from agentops.core.graph import StateGraph

g = StateGraph("demo")
g.add_node("plan", plan_fn)
g.add_node("search", search_fn, agent="retriever")
g.add_edge("plan", "search")
g.add_conditional_edge("search", route, {"ok": "answer", "retry": "search"})
g.set_entry("plan"); g.set_finish("answer")
g.compile().run(state, max_steps=8)
```

## trace 长什么样

```json
{"step": 3, "node": "search", "tool": "search_literature",
 "ms": 412, "tokens": 183, "ok": true, "retry": 0}
```

## 现在的问题

- 覆盖率用关键词判，问什么都能过
- 没有并发、没有超时熔断，trace 没脱敏
- FakeLLM 是规则策略，eval 的 1.00 只说明图通了，不代表模型能力

## 待办

接真模型重跑，把掉多少记下来。
