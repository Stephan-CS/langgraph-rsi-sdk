# 把已有 LangGraph 接到真实 CoSens SDK

这个小包可以独立使用。适配器、回执核对和版本管理文件来自 LangGraph RSI V2，增加了真实客户端入口和协议测试。适用 Python 3.12、LangGraph 1.3.6 和 PyPI 的 cosens 0.11.15。V2 原有的 run_pipeline.py 是离线演练，配置密钥不会改变演练逻辑。

## 已经有业务图和 RSIClient

安装 `python -m pip install -r requirements.txt`。已有业务图可以沿用原先的模型客户端，无需安装示例用的 langchain-openai。

下面假定 builder 是原项目调用 compile() 之前的 StateGraph，模型节点名为 agent，sdk 是已经创建的 cosens.rsi.RSIClient。saver 沿用原项目已有的 checkpointer，没有则省略这个参数。传入真实节点名称。业务图和 SDK 客户端的生命周期均由应用管理。

```python
from real_sdk import attach

# 应用启动时编译一次
rsi, graph = attach(builder, sdk, node="agent", checkpointer=saver)

# 每次交付创建新的 Turn。首次无经验，只采集轨迹
turn = rsi.turn(delivery_id=delivery_id)
config = turn.config({"configurable": {"thread_id": thread_id}})
result = graph.invoke(payload, config)
print(turn.status, turn.events)
```

原图应使用字典型 messages 状态，目标模型节点要读取完整的 messages 列表。仅取最后一条用户消息会丢掉临时注入的方法。适配器针对顶层单个叶子模型节点，不支持节点缓存和节点超时策略。即使 SDK 已经创建，仅执行上面的首次请求也不会向 CoSens 提交学习材料。

同一会话可以复用 thread_id。不同交付使用独立 delivery_id，重试同一交付要保持 delivery_id 和证据一致。若需要暂停和恢复，保留原 Turn 及原线程。Turn 存在内存中，跨进程接收反馈还需要应用持久化必要的脱敏事件和版本信息。异步项目使用 graph.ainvoke 和 turn.asubmit。

## 只有 CoSens 云端凭据

通过应用原有的凭据管理方式提供 COSENS_API_KEY。另设 COSENS_REGION 为所属区域 CN 或 US。区域变量由 real_sdk.py 读取并显式传给 SDK。使用虚拟用户的应用可以由可信后端传 COSENS_VIRTUAL_USER_ID，不同虚拟用户使用独立客户端。不要把密钥写入文件、代码或对话。

```python
from real_sdk import cloud_client
sdk = cloud_client()
# 将 sdk 传给 attach。云端客户端随服务关闭时调用 sdk.close()
```

```bash
python real_sdk.py check
python real_sdk.py catalog
```

check 只检测变量是否存在，不联网也不验证密钥。catalog 请求云端目录，只显示有活动版本的方法 ID。返回空列表说明请求成功且没有列出的活动方法。命令行不会创建学习任务。

## 确认反馈后启动学习

执行以下调用会创建真实学习任务，可能产生费用。请在应用确认用户同意、材料可以提交之后调用。accepted_answer 是已核实的正确交付，失败时不要回填失败答案。传入的题目、正确答案、反馈以及轨迹里的节点与工具名都要先审查。

```python
if approved:
    receipt = turn.submit(
        confirmed=True, question=approved_question,
        accepted_answer=verified_answer, feedback=approved_feedback,
        update=False,
    )
    execution_id = receipt["id"]  # 在服务端保存，供后台查询
```

首次创建使用 update=False。只有已注入并明确要修订该方法，且云端活动基准与请求中使用的一致时才用 update=True。Turn 记录了工具和节点事件，没有自动取得完整业务工具参数、工具结果或执行权限。

```python
from candidate import inspect_run

job = inspect_run(sdk, execution_id, rubrics=True)
print(job["status"], job["test_status"], bool(job["recipe"]))
```

queued 或 running 表示稍后查询。若存在未回答问题，请在对应账号处理澄清。如果 SDK 返回续跑 ID 改用新 ID。若 job["recipe"] 为空则保留原方法。即使 SDK 认为可发布，还要经过真实业务图的独立验证。

## 让下一次请求使用验证过的版本

```python
from langgraph_rsi import NoRecipe
from replay import HostReplay
from rollout import Channel

# 在可信隔离环境中执行，切断普通节点、路由和工具的生产写操作
suite = HostReplay(
    test_builder, tools=test_tool_nodes, cases=cases, judge=judge,
    node="agent", suite_id="my-graph-1", isolated=True,
)
channel = Channel("private/versions.sqlite", trusted_scope)
if job["recipe"]:
    # 仅为首次建立且线上尚未使用任何方法的通道执行一次
    try:
        channel.active()
    except LookupError:
        channel.bootstrap(NoRecipe(job["recipe_id"]))
    selection, report = channel.evaluate_execution(suite, sdk, execution_id)
    print(report["gate"], report["regressions"])

# 只在当前场景建立了通道之后使用。若拒绝候选，将继续保留原有版本
# next_turn = channel.turn(rsi, delivery_id=next_delivery_id)
# output = graph.invoke(next_payload, next_turn.config(next_config))
```

每个 trusted_scope 由可信租户身份、任务和方法共同决定。已有受信任的线上基准时应从该精确快照初始化。测试图与真实业务图保持同一决策逻辑，每个顶层 ToolNode 都要用同名测试工具替换。isolated=True 只表示宿主确认已隔离，无法阻止任意 Python 函数对外写入。cases、judge、工具映射数据结构参见 scenarios.py。默认检查修复、历史、边界、无关四组。实际接入请换为业务样本和判分逻辑，不要用示例内的固定规则代理评判任意真实 Recipe。

## 如果手里的是大模型 SDK

已有 LangChain 聊天模型可以调用 `builder = build_chat_graph(model, tools)`。该函数在 real_sdk.py 中，模型需支持 bind_tools 和 invoke，且支持工具调用、工具结果消息和完整历史。原生供应商 SDK 也可保留在原模型节点中，按 LangChain 消息协议转换输入输出。模型凭据和 CoSens 凭据分别管理。

若仅想用支持工具调用的 Chat Completions 兼容端点试跑，请安装以下可选依赖，并给进程提供 MODEL_ID、MODEL_BASE_URL 和 MODEL_API_KEY。MODEL_BASE_URL 为可信模型网关的 API 根地址，通常以 /v1 结尾。该命令将发送问题及测试工具输出给模型服务，可能消耗模型额度。

```bash
python -m pip install -r requirements-model.txt
python real_sdk.py ask "查询小林的直播数据"
```

上述命令只调用模型，配合本地合成直播及订单工具。要在隔离样例中预览已经通过 SDK 检查的特定学习任务，可再提供 CoSens 凭据，并执行下方命令。这会把相应方法正文发送给模型，需确保允许共享。预览不会切换业务版本。

```bash
python real_sdk.py ask "查询小林的直播数据" --execution-id "$EXECUTION_ID"
```

## 验证边界

运行 `python -m unittest -v test_real_sdk`。测试使用 requirements-model.txt，真实执行 Python SDK 客户端、LangGraph、ChatOpenAI 和 ToolNode，通过进程内 MockTransport 替换两个远端服务。覆盖目录读取、确认后幂等提交、失败候选拦截、精确版本注入及多次工具调用。未使用真实账号或外部服务。测试服务返回预设决策，不能据此推断实际模型质量。

参考 [CoSens 0.11.15](https://pypi.org/project/cosens/0.11.15/) 与 [LangChain ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)。
