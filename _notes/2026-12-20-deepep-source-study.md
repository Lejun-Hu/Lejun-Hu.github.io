---
title: "【未完成】DeepEP 源码学习笔记"
permalink: /notes/deepep-source-study/
date: 2026-12-30
category: "集合通信"
tags: ["DeepEP", "MoE", "Expert Parallel", "NCCL", "GIN", "对称内存", "NVSHMEM", "源码分析"]
description: "DeepEP 源码学习笔记（初稿）：从 MoE 的通信特征出发，沿 Python 入口、C++ runtime、JIT 编译到 GPU 内核逐级拆解调用链，说明 DeepEP 如何复用 NCCL 的通信器、对称内存与 GIN 后端完成不规则 all-to-all。"
published: true
---

本文是《[NCCL 源码学习笔记](/notes/nccl-source-study/)》的姊妹篇。NCCL 笔记讲的是通用集合通信库如何建网、如何调度、以及 GIN 与对称内存这些底层能力的机制；本文讲的是**一个上层库如何把这些能力当作接口使用**，去解决 NCCL 的集合操作本身不擅长的问题。前者回答「能力从哪来」，后者回答「能力被谁用、怎么用」，两篇合起来才是一条完整的链路。

承接这个视角往下看：读完 NCCL 笔记，读者应当已经对它如何建立通信域、如何探测拓扑并组织 Channel 与 Connector、如何把一次集合操作调度到设备端有了整体印象，也大致清楚它在整个 AI 软件栈中承担的角色。带着这份认知进入 DeepEP 的源码，门槛会低很多：它的代码体量与结构复杂度都远小于 NCCL，几乎不需要再补新的基础概念。但体量小并不意味着可以略读——正因为大量底层工作已经由 NCCL 承担，DeepEP 剩下的代码才更集中地暴露了它的设计选择，即如何用这些底层能力处理 MoE 场景下不规则、数据相关的通信。因此在阅读时不妨把节奏放慢：不必再为理解机制本身耗费精力，而是多问一句，这里为什么这样调用 NCCL、换一种组织方式会付出什么代价。

DeepEP 是 DeepSeek 开源的专家并行（Expert Parallelism, EP）通信库，全名 DeepEveryParallel。它面向 MoE（Mixture of Experts，混合专家）模型训练与推理中的 token 分发与回收，提供高吞吐、低延迟的 all-to-all GPU 内核；all-to-all 指每个 rank 都向其余 rank 发送数据、同时从其余 rank 接收数据的通信模式，仓库另外提供 PP、CP、Engram 的实验性原语。

在真正进入 DeepEP 之前，有几个基础概念值得先重新温习一遍。最先要明确的是一个区分：一次通信是用普通访存指令完成的，还是作为一次网络传输提交给网卡完成的。NCCL 的设备侧能力正按这条界线分成两类。同一 P2P 可达域内的设备之间，取到对端地址后就能用普通的 load/store 指令读写，NCCL 把这类设备称为 LSA（Load/Store Accessible）；跨节点的 RDMA 网络则必须由网卡转发，调用方提交的是一次传输请求而不是一条访存指令，这类能力称为 GIN（GPU-Initiated Networking），指由 GPU 内核线程直接发起网络传输的设备侧 API。NCCL 的 GIN 设计文档把这条界线写得很直接：对称内存把分布式系统中的对端内存抽象进平坦虚拟地址空间，但「通信路径本身仍需要不同的语义」——NVLink/PCIe 点对点用普通内存语义即可，RDMA 横向扩展网络则需要 GIN 在设备侧发起「消息语义（message-semantic）」的网络传输。

内存语义（memory semantics，也称访存语义）的表现形式是一条 load 或 store 指令，没有独立的「提交」与「完成」步骤。地址本身就是目的地的标识；写入的可见性与先后顺序由指令的内存序（memory order）决定，而 PTX 的内存序通常由「语义」与「作用域」两个独立标注组合而成。DeepEP 发布计数时用的 `st.relaxed.sys` 就是这样一个组合：`relaxed` 表示这次存储不附带跨线程排序约束，只保证写入本身的原子性（需要「先写数据、再更新计数」时则额外插入 fence 或使用 `release` 语义）；`sys` 是作用域标注，覆盖整台机器（包括主机 CPU 与同一 NVLink/PCIe 互联域内的其他 GPU），高于仅限线程块的 `cta` 和仅限单卡的 `gpu`。这条路径能否使用只取决于两端是否处于同一 P2P 可达域（NCCL 以 `nvidia-smi topo -p2p p` 判定，涵盖 NVLink 与部分 PCIe P2P 互连）；目标一旦在另一台机器，其显存不在本进程地址空间内，load/store 无从表达。

消息语义（message semantics）的表现形式是「提交请求 → 网卡执行 → 完成通知」三段。调用方描述的是「把哪段本地数据写到对端窗口的哪个偏移、写到哪个 rank」，在底层对应向 QP 发送队列写入 WQE（`opcode=RDMA_WRITE`、远端地址、rkey/lkey 等）并写 doorbell 通知网卡异步执行，完成情况通过完成队列或信号回告。因此消息语义的接口需要窗口句柄、窗口内偏移与目标 rank 三项信息（对应 2.5 节 `handle.cuh` 的 `gin.put`），而不是一个裸指针；它不受访存域限制，代价是请求队列与完成通知带来的额外延迟。

下表把两类语义的差别归纳成五行，关注「目的地如何标识」与「完成如何得知」两行，它们决定了两套接口的参数形态。

| 维度 | 内存语义（LSA） | 消息语义（GIN） |
|------|----------------|----------------|
| 通信的表现形式 | 一条 load/store 指令 | 一次提交给网卡的传输请求 |
| 目的地如何标识 | 虚拟地址 | 窗口句柄 + 窗口内偏移 + 目标 rank |
| 适用范围 | 同 P2P 可达域（NVLink、部分 PCIe） | 跨节点 RDMA 网络 |
| 完成如何得知 | 由指令内存序与硬件一致性保证 | 完成队列或 signal 通知，需显式 flush 与等待 |
| DeepEP 中的体现 | `put_value` 直写、`get_sym_ptr` 直写（`handle.cuh`） | `gin.put` / `gin.get`（`handle.cuh`） |

DeepEP 在同一份内核里按目标 rank 是否可达选择其一，2.4 节 `dst_ptr != nullptr` 的分流与 2.5 节 `put_value` 的两条分支都由这张表决定。

全文分三章，下表列出各章关注的问题与读完应掌握的内容。

| 章节 | 关注的问题 | 读完应掌握 |
|------|-----------|-----------|
| 一、问题背景 | MoE 的通信与常规集合通信差在哪里、V1/V2 有什么区别 | 为什么 NCCL 的等量集合操作无法直接表达 MoE 通信；DeepEP 划分的三类场景及各自优化目标；V1 与 V2 在依赖和实现上的差异，以及本文以 V2 为主路径的原因 |
| 二、代码骨架 | 一次 `dispatch` 从 Python 调用到 GPU 内核经过了哪些层 | 一次调用经过的每一层及其职责：Python 参数整理、C++ 启动准备、JIT 生成与启动、内核三阶段、`EPHandle`；初始化期与调用期分别产出什么、被谁复用 |
| 三、设计要点 | 这些实现解决了什么工程问题 | 定制 all-to-all 内核如何应对动态布局；内核级 GIN 把通信与计算的重叠细化到什么粒度；低延迟路径做了哪些取舍；按调用链顺序阅读源码的路线 |

前置知识：第二章会反复使用 NCCL 的 `ncclDevComm`、`ncclWindow_t` 以及 Team、QP、TMA、SM 等概念，本文不解释其定义与内部机制，统一见《[NCCL 源码学习笔记](/notes/nccl-source-study/)》第四章。继续阅读前可以用这几个概念做一次自检：设备侧上下文、窗口注册、Team 的 rank 划分、warp 与 QP 的关系是否都能说清；有不熟悉的项，先回读该章再进入第二章。

---

## 一、问题背景：MoE 为什么需要专门的通信库

本章不进入代码，先说明三件事：MoE 的通信与稠密模型差在哪里，DeepEP 用什么思路处理这些差异，以及仓库中两代实现应当如何区分。第二章的调用链与第三章的设计取舍都以这三件事为前提。

### 1.1 稠密模型与 MoE 的通信差异

要理解 DeepEP 为什么存在，先看它处理的通信形态与稠密模型差在哪里。稠密模型训练里最有代表性的通信操作是 AllReduce：每个 GPU（对应一个 rank，即通信组内的进程编号）算一部分梯度，再做一次全局归约。这类数据流是对称且规整的：每个 rank 发出与接收的字节数相同，通信对象覆盖全体 rank，消息形状在初始化时就能确定。NCCL 的 Ring/Tree 算法、channel 切分与带宽模型，都是围绕这种规整模式设计的。

MoE 改变了通信的发起方式。MoE 层里每个 token（一个输入向量）由路由结果决定交给哪几个专家（如 top-2，即取权重最高的 2 个专家），专家分布在不同 GPU 上，于是产生两个阶段：

- **Dispatch（分发）**：本地这批 token 按各自的路由结果发往不同的目标 rank。token A 去 rank 1 的专家 3，token B 去 rank 5 的专家 7，去向逐 token 不同。
- **Combine（回收）**：专家算完后，结果送回 token 原来的 rank 做加权求和，是 dispatch 的逆向路由。

两类负载的差别可以按四个维度对照：

| 维度 | 稠密层（AllReduce） | MoE 层（dispatch/combine） |
|------|---------------------|----------------------------|
| 通信对象 | 全体 rank，模式固定 | 由每个 token 的 top-k 路由决定，目标逐 token 不同 |
| 单次数据量 | 各 rank 收发字节数相同 | 各 rank、各专家不均衡，随本步路由变化 |
| 形状何时可知 | 初始化或编译期 | 运行期，且每步都可能变化 |
| 优化目标 | 大消息下的带宽利用率 | 带宽与延迟并重，还要与专家 GEMM 重叠 |

前三个维度带来三个工程性质，也是通用集合操作难以处理的部分：

1. **数据量不均衡**：各 rank 发出的 token 数、各专家收到的 token 数随每步路由变化，可能相差数十倍。
2. **数据相关且稀疏**：谁发给谁、发多少取决于本步的 `topk_idx`，无法在初始化时固定。
3. **需要与计算深度重叠**：专家 GEMM（通用矩阵乘）很贵，通信必须尽量与它并行，否则直接拉低吞吐。

NCCL 确实提供 `ncclAlltoAll`，但它是等量规整的。头文件注释写明「每个设备向所有其他设备发送 `count` 个值，发往 rank j 的数据取自 `sendbuff+j*count`，从 rank i 收到的数据放在 `recvbuff+i*count`」（`src/nccl.h.in:534-541`，函数声明在 `:542-543`）。每个 (rank, peer) 对的量固定为 `count`、偏移固定为 `j*count`，无法表达 MoE 这种逐 token 变化、各对不等量的发送布局。DeepEP 因此没有复用集合操作，而是自己实现 all-to-all 内核。

### 1.2 DeepEP 的总体思路

在进入代码之前，先确定 DeepEP 的定位：它是一个**库**，不是新的通信运行时。它不自己实现网络协议，也不重写集合通信，而是把 MoE 的路由语义（逐 token、不均衡、动态）翻译成通信原语，补上 NCCL 集合操作无法表达的部分。理解这一点，后面所有分层才有依据。

从算法角度看，DeepEP 真正自研的部分只回答三个问题：**发给谁、发多少、放在哪**（布局），**用哪条路径搬**（选路），**什么时候算搬完**（到达保证）。这三件事都在 GPU 内核里完成。其余部分是把这套算法接到已有的传输与资源体系上：V2 接 NCCL 的 communicator、对称内存窗口与 GIN，V1 接 CUDA IPC 与 NVSHMEM。也就是说，DeepEP 依赖的并不是「NCCL 这个库」本身，而是「设备侧可编程的网络与内存访问能力」，这项能力由哪个库提供属于版本层面的选择（1.5 节）。

按这个分工，本节把 DeepEP 的代码分成三层。下表给出三层各自的位置与职责，读表时注意「实现位置」一列，它标出了哪些代码属于 DeepEP 自己：

| 层次 | 实现位置 | 负责什么 |
|------|---------|---------|
| 布局与调度 | `deep_ep/include/deep_ep/impls/*.cuh` 的自研内核 | 逐 token 路由、计数、前缀和、slot 分配、搬运、到达保证 |
| 传输原语 | NCCL 设备侧 API（V2）或 NVSHMEM（V1） | LSA 直写、GIN put/get、signal，以及按拓扑选路 |
| 资源与生命周期 | Python 接口、C++ runtime、NCCL 的 Host 侧 | communicator、对称内存窗口、devComm、QP 与 signal 配额 |

三层中只有第一层是 DeepEP 独有的算法，后两层是把它接到现有生态上的接口与资源管理；三层构成语义层、传输层与资源层的完整分工，下面逐层说明。

第一层是布局与调度，全部在内核里完成。dispatch 与 combine 不调用 NCCL 的集合 API，而是把「每个 token 去哪个 rank、每个 rank 收多少」的计算放进内核——布局不由 Host 预先算好再传进来，而由 GPU 线程在搬运前现场统计。执行统计的是 **notify warp**：CUDA 以 warp（32 线程）为调度单位，dispatch 内核把每个 block 的 warp 分成两类角色，前 4 个 warp（`kNumNotifyWarps`）作为 notify warp，只做计数、等待与通知；其余作为 dispatch warp，只做数据搬运（角色划分见 `deep_ep/include/deep_ep/impls/dispatch.cuh`）。notify warp 用共享内存原子加逐 token 统计 rank 与 expert 计数，再经前缀和算出各段起始偏移，布局计算与数据搬运因此在同一内核内完成（2.4 节）。

第二层是传输原语。这一层把内核算出的「发给谁、发多少」变成实际的内存写或网络操作，V2 通过 NCCL 的设备侧 API 完成：`ncclGin` 的 put/get 接收「窗口句柄 + 偏移 + 目标 rank」三个参数（`deep_ep/include/deep_ep/common/handle.cuh`），不限定发送布局，正好适配逐 token 路由。communicator 与窗口的创建发生在第三层，这一层只负责使用它们。

传输原语有两条路径。目标 rank 与自己在同一 NVLink 域内时，对称内存窗口会为每个 peer 映射出一个本地可直接使用的 **LSA 指针**（由 `ncclGetLsaDevicePointer` 取得，Host 侧缓存在 `nvl_window_ptrs`，设备侧由 `get_sym_ptr` 按 peer 换算）。拿到该指针后，内核用 **TMA store**（Tensor Memory Accelerator 的异步块写指令 `cp.async.bulk.global.shared::cta`，封装在 `ptx::tma_store_1d`）把共享内存中准备好的整块数据直接异步写入对端显存，再通过 commit/wait 追踪完成。目标在另一台机器时改走 `gin.put`，由网卡转发。两条路径由 `get_sym_ptr` 的返回值判定，2.4 与 2.5 节展开。

**第三层是资源与生命周期。** 这一层位于 Host 侧，只在初始化期执行一次。V2 在这里取得或新建 communicator（`deep_ep/utils/comm.py`），创建 `ncclDevComm`（`csrc/kernels/backend/nccl.cu`），注册对称内存窗口并取得 LSA 指针，GIN 的 QP、signal 与连接也按 `reqs` 在这一步分配。资源就绪后由内核反复复用，每次 `dispatch` 不再触碰控制面（2.2、2.3 节）。V1 的对应物是 CUDA IPC 与 NVSHMEM 的初始化、对称堆和 team（2.8 节）。

**Python 与 C/C++、CUDA 各自负责什么。** DeepEP 的策略参数几乎都来自模型配置——hidden 大小、专家数、top-k、SM 与 QP 数、是否 FP8——用 Python 表达最直接，也能与 PyTorch 的 tensor、流和事件配合。`ElasticBuffer`（`deep_ep/buffers/elastic.py`）承担这层翻译：把路由语义整理成内核参数，按公式算出 SM 与 QP，管理 `EPHandle` 的生命周期与缓存（2.6 节）。性能关键的部分下沉到 C/C++ 与 CUDA：C++ runtime（`csrc/elastic/buffer.hpp`）负责缓冲区校验、Host workspace 清理与内核启动，CUDA 代码负责实际搬运。仓库里保留 `.cu` 有三个原因：V1 的内核与 IBGDA 适配必须在安装期编译；pybind 绑定与后端适配（`csrc/python_api.cpp`、`csrc/kernels/backend/nccl.cu`、`nvshmem.cu`、`cuda_driver.cu`）是编译产物；V2 的内核虽然改为运行期 JIT，仍以 `.cuh` 形式随包分发，JIT 只是把编译推迟，并没有取消 CUDA 代码。因此 DeepEP 管理的对象可以归为四类：布局、资源、调度、数据格式。

**Host 与 Device 的分工。** 容易混淆的是执行位置。NCCL 两侧都有代码：Host 侧负责建链、注册内存、创建 devComm 并分配 QP 与 signal；Device 侧以头文件形式提供内联 API（`nccl_device.h`、`gin.h`），`ncclGin` 的 put/get/signal 都在其中。DeepEP 的 `handle.cuh` 直接 include 这些头文件，所以 GIN 的设备侧函数是被 DeepEP 内核内联调用的库函数，不是独立内核，NCCL 也不会替 DeepEP 启动内核。

内核由 DeepEP 自己启动。V1 在安装期编译好内核，运行时用 `csrc/kernels/legacy/launch.cuh` 启动；V2 由 `DispatchRuntime::launch` 经 `LaunchRuntime::launch`（`csrc/jit/launch_runtime.hpp`）调用 `jit::launch_kernel`，最终走 `cudaLaunchKernelExC` 或 Driver API 的 `cuLaunchKernelEx`，cooperative、cluster、PDL 这些启动属性也在这一层设置（2.3 节）。

这三层之外还有两个贯穿全局的设计：通信由 GPU 内核线程直接发起，不必经过 Host 代理线程提交，重叠粒度因此能细到 warp 与 token（3.2 节）；对外只保留 `ElasticBuffer` 一个接口，SM 与 QP 数量由 `get_theoretical_num_sms` / `get_theoretical_num_qps` 按公式计算而非人工配置。三种层次的分工与这两个全局设计构成 DeepEP 的实现框架，1.3 节接着看这个框架要处理的三类场景。

### 1.3 DeepEP 面向的三类场景

同样是不规则 all-to-all，不同部署形态的优化目标并不相同。DeepEP 按数据路径把问题分成三类，这一划分也决定了后续内核的分流方式。V1 的 `Buffer` 类在 docstring 里直接列出这三类（`deep_ep/buffers/legacy.py:15-19`，三条列表项在 `:17-19`）：

| 场景 | 数据路径 | 优化目标 |
|------|---------|---------|
| 高吞吐节点内（intranode） | NVLink | 充分利用机内带宽 |
| 高吞吐节点间（internode） | RDMA 走跨机 + NVLink 走机内 | 两级带宽叠加、吞吐优先 |
| 低延迟（low-latency） | 纯 RDMA | 推理 decode 阶段的延迟优先 |

前两类面向训练与 prefill，追求带宽；第三类面向推理 decode，追求延迟。`docs/legacy.md:9-11` 补充了这两条路线：`docs/legacy.md:9` 的高吞吐内核针对 NVLink 域到 RDMA 域的非对称带宽转发做了优化，`docs/legacy.md:11` 的低延迟内核用纯 RDMA 并采用 hook 式的通信-计算重叠，不占用 SM。

V2 把三者收进统一的 `ElasticBuffer` 接口，底层仍按拓扑分流：2.4、2.5 节会看到 `is_nvlink_accessible` 决定机内直写还是走 GIN put，这是同一套分流逻辑在新架构里的延续。

这三类场景都属于 EP 的 all-to-all，而 `ElasticBuffer` 还承载另一类实验性原语，其中 Engram 的数据方向与 EP 相反。接口注释把它写作「remote KV cache fetch」（`deep_ep/buffers/elastic.py:199`），`README.md:3` 把它归为 remote memory access（远程内存访问）原语，`README.md:23` 称其为「0 SM Engram (with RDMA)」。它不参与 token 路由，而是按索引把远端的一张表取回本地。

它处理的是一张按条目编号的表，形状 `[num_entries, hidden]`，每一行是一个条目（一个 hidden 维向量），FP8 模式下另有按 128 通道分组的缩放因子表（`elastic.py:569-581`）。访问方式是「按编号取行」：调用方给出 `indices`，形状 `[num_tokens, num_entries_per_token]`，每个 token 固定命中若干条（`elastic.py:584-604`）；这些编号由上层模型产生，DeepEP 只负责按编号取回，不判断该命中谁。测试的默认规模是每 rank 存 524288 条、每 token 取 24 条、`hidden` 为 128、编号全局随机（`tests/elastic/test_engram.py:108-111`、`:56-57`），可以看出它的形态是「表远大于单卡显存、每 token 只访问固定少数条目」。表写一次、读多次，因此放在 CPU 内存段（`csrc/elastic/buffer.hpp:229-236`），不会被每步更新。

这种形态在真实模型里有四类对应场景。第一类是查找式记忆层：模型把一部分知识从 FFN 权重搬到一张可训练的只读大表，每个 token 用哈希或路由算出一组编号，命中固定条数后取回向量参与计算；表能到几十 GB，只能按条目切到多卡。第二类是超大 embedding 或词表，以及推荐系统的特征表：查询是按 ID 取若干行，分布长尾、单次命中很少，表大到单卡放不下时按行切分。第三类是长上下文推理的 KV cache：它同样会超过单卡显存、按层或头分散在多机，但访问是顺序的、按位置块读取，DeepEP 为它单独提供了 CP 原语（`README.md:25` 的 0 SM CP），Engram 并不承担这一类。第四类是「记忆专家」：把条目当作一种稀疏专家按条目切分，形态与 MoE 相似，只是通信方向相反——MoE 把 token 推给专家，Engram 把条目拉回本地。

这四类的共同点是「参数按条目编号切分」，与 TP、CP 的切分维度不同。TP 切张量维（头、hidden），每张卡持有自己那部分的 K/V，靠 all-reduce 合并，不需要跨卡取表；CP 切序列，访问是顺序块，靠交换 K/V 完成。MoE 虽然也是参数分片加稀疏访问，但它把 token 推给专家，而 Engram 把条目拉回本地：条目小（hidden 128）、每 token 只取 24 条，拉回比推送更省，owner rank 也不必运行内核。

没有 Engram 时，这类需求有三条传统实现，各有明显代价：全量复制，把整张表 `all_gather` 到每张卡再本地切片（测试的参考实现正是这种，`tests/elastic/test_engram.py:61-63`），显存随 rank 数放大；请求-应答，把索引发给 owner、对方查表回传，两跳通信且 owner 要起内核；Host 中转，表放 CPU、由 Host 拷贝到 GPU，延迟高且占 CPU。Engram 把三条合并成一次远程读，owner 不参与、索引也不必提前在 rank 之间交换。这也是它与 EP dispatch 最实质的区别：dispatch 的接收方必须参与布局计算与整理，Engram 的拥有方只是被动提供内存。

它是实验性功能（`README.md:31`），且只解决「按索引取数」这一段：索引如何产生、命中率如何保证，由调用方的模型负责，不在本仓库范围内。它适合只读或写一次读多次的表，不适合每步都更新的缓存。

### 1.4 V1 与 V2：两代实现的区别

读代码前需要先分清两代实现，否则会把两套初始化路径混在一起。当前源码是 v2.1.0（`deep_ep/__init__.py:97`），两代接口并存：`deep_ep/buffers/legacy.py` 的 `Buffer` 是 V1，`deep_ep/buffers/elastic.py` 的 `ElasticBuffer` 是 V2。两代在初始化方式、内存来源与资源管理上差别很大，混读会得到相反的结论。本节只保留影响使用方式与核心机制的差异，逐项实现放在 2.8 与 3.3 节。

| 维度 | V1（`Buffer`） | V2（`ElasticBuffer`） |
|------|----------------|----------------------|
| 跨节点后端 | NVSHMEM + IBGDA | NCCL Gin |
| 机内通信 | CUDA IPC 共享内存（`csrc/legacy/buffer.hpp:49,132-136`） | NCCL 对称内存窗口 + LSA 指针 |
| NCCL communicator | 不使用 | 默认复用 PyTorch 的 `comm`，旧版或需要 CPU 段时自建（`deep_ep/utils/comm.py:42-75`） |
| 收发内存 | `nvshmem_align` + CUDA IPC | `ncclMemAlloc` 或 GPU/CPU 混合的弹性内存 |
| API 形态 | 高吞吐 `dispatch`/`combine` 与低延迟 `low_latency_*` 分开，需手工设 SM 与 chunk 配置 | 统一为 `ElasticBuffer`，SM 与 QP 按公式计算 |
| 内核交付 | 安装期编译 | 运行期 JIT（`README.md:13`） |
| 资源单位 | 一个 channel 独占两个 block，SM 数静态给定 | warp 级共享 SM，通道数与 SM 数解耦 |

核心机制上，V1 把通信建立在自己的两套资源上：机内用 CUDA IPC 映射对端显存，跨节点用 NVSHMEM 的 unique ID 与对称堆，低延迟模式下还会按节点内位置切出子 team（`csrc/kernels/backend/nvshmem.cu:49-76`、`csrc/legacy/buffer.hpp:255-285`）。V2 把两者都换成 NCCL 的对称内存窗口：同一段窗口既供机内的 LSA 直写，也供跨机的 GIN put/get 使用（`nccl.cu:134-147`）。相比 V1，V2 少了一套 NVSHMEM 初始化状态、一套独立的内存体系，以及一套 QP 与连接管理，后者交给 communicator 的 transport 层（`src/gin/gin_host.cc:141-155`）。legacy 接口仍然依赖 NVSHMEM（`README.md:83-84`，安装时仍会链接），V2 只是不再在通信路径上初始化它。

使用上的差别集中在三处。第一，V2 默认复用 PyTorch 的 communicator，只在旧版 PyTorch 不暴露 `_comm_ptr` 或启用 CPU 弹性内存段时自建；V1 全程不持有 `ncclComm_t`（`legacy.py:33-136` 交换的是设备 ID、CUDA IPC handles 与 NVSHMEM unique ID）。第二，V2 的 SM 与 QP 默认由公式算出，V1 需要用 `set_num_sms` 与 `get_*_config` 手工配置（`legacy.py:154-163`、`:233-257`）。第三，V2 不再提供零 SM 占用的 RDMA 低延迟路径（`README.md:30`），依赖该能力的推理场景仍需参考 V1 的实现（3.3 节）。

内核交付方式也变了：V1 在安装期编译（`setup.py:100`），V2 改为运行期 JIT，按模板参数生成特化内核；首次使用某个形状要付一次编译开销，之后命中磁盘缓存（`README.md:347`）。

V2 对 NCCL 的依赖从「无」变成「贯穿初始化与内核」，因此本文以 V2 为主路径；V1 的初始化与后端细节在 2.8 节说明。两代之间还有一处需要单独澄清：V1 的 IBGDA 同样是由 GPU 发起网络，换成 GIN 并不是因为发起方式有问题，下一节说明真正的差别在哪几层。

### 1.5 从 IBGDA 到 GIN：同样由 GPU 发起，差别在哪几层

上一节把后端切换概括为「更轻量」，但没有回答一个自然的疑问：V1 的 IBGDA 已经让 GPU 直接触发网卡，这个方向本身没有问题，为什么要换掉它？本节回答三件事：两种方案在发起方式上是否相同、真正的差别分布在哪几层、换掉之后得到了什么又失去了什么。读完应能判断：再遇到「GPU 发起网络」这类说法时，需要继续追问的是资源由谁管理，而不是由谁发起。

先确认相同点。IBGDA 是 InfiniBand GPU Direct Async 的缩写，让 GPU 线程直接向网卡提交请求，V1 通过环境变量启用它（`NVSHMEM_IB_ENABLE_IBGDA=1`，`deep_ep/buffers/legacy.py:109`）。V2 的 GIN 同样由内核线程发起，`NCCLGin` 构造时创建的 `ncclGin` 对象就是设备侧句柄（`deep_ep/include/deep_ep/common/handle.cuh:31`）。两者都不经过 Host 代理线程，所以「GIN 也是 GPU 发起通信」这个判断成立；性能上 V1 也没有明显短板，`docs/legacy.md:21-26` 的 internode 测试在 EP16 到 EP64 上达到 43–58 GB/s。差别不在发起方式，而在下面四层。

**差别一：设备侧实现由谁维护。** V1 为了让内核直接发 RDMA，实际把 NVSHMEM 的设备侧 IBGDA 代码复制进了仓库：`csrc/kernels/legacy/ibgda_device.cuh:5-7` 的注释写明它改自 `nvshmem/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh`，`:12-13` 还 include 了 `non_abi/` 下的内部头文件。这份代码要自己填 WQE、写门铃、加发送锁、按批提交请求（`ibgda_write_rdma_write_inl_wqe`、`ibgda_ring_db`、`ibgda_post_send`、`ibgda_submit_requests`，见 `:120-168`、`:170-203`）。下面这段是门铃写入，重点看它把索引直接写到网卡寄存器地址：

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/legacy/ibgda_device.cuh:120-126 原文，未省略
__device__ static __forceinline__ void ibgda_ring_db(nvshmemi_ibgda_device_qp_t* qp, uint16_t prod_idx) {
    // 笔记：tx_wq.bf 是网卡的门铃（BlueFlame）寄存器地址，GPU 往这里写索引即可触发发送
    auto bf_ptr = reinterpret_cast<uint64_t*>(qp->tx_wq.bf);
    // 笔记：把生产者索引与 QPN 打包成 8 字节控制段
    ibgda_ctrl_seg_t ctrl_seg = {.opmod_idx_opcode = HtoBE32(prod_idx << 8), .qpn_ds = HtoBE32(qp->qpn << 8)};

    EP_STATIC_ASSERT(sizeof(decltype(&ctrl_seg)) == sizeof(uint64_t), "");
    // 笔记：以 release 语义写到 BAR，通知网卡取走已填好的 WQE
    st_na_release(bf_ptr, *(reinterpret_cast<uint64_t*>(&ctrl_seg)));
}
```

V1 的内核自己维护 QP 的生产者索引并直接写网卡门铃，这层代码与 NVSHMEM 的内部头文件绑定；`non_abi` 这个路径名意味着接口不承诺 ABI 稳定，NVSHMEM 升级时兼容性没有保证。V2 不再碰 WQE：内核只调 `gin.put(...)`（`handle.cuh`），WQE 分配与门铃写入由 NCCL 设备侧的 `ncclGin` 对象在同一条 GPU 线程上完成。这里转移的是这段代码的维护责任，不是执行位置。

> 补充：「交给 NCCL」不会把任务转给 Host。执行者是 NCCL 的设备侧对象 `ncclGin`，与 DeepEP 内核运行在同一条 GPU 线程上；Host 只在初始化期参与建链、内存注册与资源分配（2.2 节）。真正决定热路径有没有 Host 参与的是 GIN 的底层后端类型：GDAKI 模式下，分配 WQE、填 WQE、写 doorbell 均在设备侧完成；PROXY 模式下，设备侧将描述符写入 pinned queue，再由 Host 的 proxy progress 线程轮询代为提交。DeepEP 只要求 GIN 能力可用，实际类型由网卡、驱动与网络插件决定。

**差别二：内存模型。** V1 的远程访问基于 NVSHMEM 的对称堆，地址来自 `nvshmem_align` 或 `nvshmem::alloc`（`csrc/legacy/buffer.hpp:255-285`）；机内访问另用一套 CUDA IPC 映射（`:49`、`:132-136`）。机内与跨机因此是两种内存对象、两套地址换算。V2 只有一段 NCCL 对称内存窗口（`ncclCommWindowRegister`，`csrc/kernels/backend/nccl.cu:140`），同一窗口既提供 LSA 指针供机内 load/store，也作为 GIN 的寻址基准（窗口句柄 + 偏移 + 目标 rank），这就是 1.2 节所说的「共用同一套地址换算」。

**差别三：通信域与连接。** V1 的通信域由 NVSHMEM 初始化时建立的 PE 集合定义，与 NCCL 无关。PE 指 Processing Element，在 DeepEP 的用法里与 rank 一一对应（`nvshmem_my_pe()` 返回本 PE 编号，`csrc/kernels/backend/nvshmem.cu:75`），所以 PE 集合就是参与 NVSHMEM 通信的 rank 集合。集合范围随模式变化：普通模式下 world 只含每个节点的一个代表 rank（`csrc/legacy/buffer.hpp:262-265` 传入 `rdma_rank` 与 `num_rdma_ranks`，不切子 team），低延迟模式下扩到全部 rank，并按 `LEGACY_NUM_MAX_NVL_PEERS`（8，`csrc/kernels/legacy/compiled.cuh:5`）切出子 team，成员是各节点内编号相同的 GPU（起始 `rank % 8`、步长 8，`nvshmem.cu:63-69`）。这套划分由 DeepEP 自己维护。V2 直接用 NCCL communicator 与三个预定义 Team（World、Lsa、Rail，`src/include/nccl_device/core.h:45-57`），连接范围还可以在 `FULL` 与 `RAIL` 之间选：前者与所有 rank 建链，后者只与同 rail 的 GPU 建链（`nccl.cu:98`、`src/gin/gin_host.cc:141-155`）。Rail 模式在大规模下显著减少连接与 QP 数量；V1 在低延迟模式下用 NVSHMEM 的 team 切分、在普通模式下用按节点代表 rank 组织的连接来模拟同样的划分，V2 则把它变成 communicator 的一项属性。

**差别四：资源申请方式。** 这一层的差别不只是「环境变量」与「结构体」两种写法，而是申请发生的时机、作用域与可观测性都不同。

V1 的申请发生在 NVSHMEM 初始化之前，靠环境变量完成。Python 侧 `Buffer.__init__` 在调用 `runtime.sync` 之前设置一组变量（`deep_ep/buffers/legacy.py:106-126`）：`NVSHMEM_IB_ENABLE_IBGDA=1` 启用 IBGDA，`NVSHMEM_IBGDA_NUM_RC_PER_PE` 指定每 PE 的 RC 队列数，`NVSHMEM_QP_DEPTH` 指定队列深度（`:113-114`），另有 `NVSHMEM_MAX_TEAMS`、`NVSHMEM_CUMEM_GRANULARITY` 等控制 team 数量与内存粒度。C++ 侧 `nvshmem::init`（`csrc/kernels/backend/nvshmem.cu:49-76`）在 `nvshmemx_init_attr` 时读取这些变量，由库内部一次性建立 PE、QP 与连接；随后 `nvshmem::alloc` 从对称堆分配缓冲区（`csrc/legacy/buffer.hpp:268`）。这条路径是进程级、隐式、初始化后不可更改：DeepEP 侧没有回读接口，只能假定库按设定值分配。

V2 的申请发生在创建 devComm 时，靠结构体显式声明。构造函数先填 `ncclDevCommRequirements_t reqs`（`csrc/kernels/backend/nccl.cu:85-98`）：`ginContextCount` 取自 `num_allocated_qps`，`ginQueueDepth` 取 `kGinQPDepth`，`ginSignalCount` 取 `num_ranks + 2 * 2`，`ginConnectionType` 按模式选 RAIL 或 FULL，另有 `ginExclusiveContexts` 与 `ginTrafficClass`。随后 `ncclDevCommCreate(comm, &reqs, ...)`（`:108`）由 NCCL 据此分配 QP、signal/counter 表与连接，并把结果写进 `dev_comm`。这条路径是声明式、可查询、随 devComm 生命周期管理：内核可以直接读 `dev_comm` 中的 context 数与 signal 表（`comm.cuh:169-173` 用 `getSignalShadowPtr` 与 `signals_table.buffer` 做 barrier），释放由 `ncclDevCommDestroy` 完成（`nccl.cu:161`）。`num_allocated_qps` 本身由 Python 侧按模式算出 17 / 65 / 129（`elastic.py:328-335`），再经 `csrc/elastic/buffer.hpp:87,114` 传入。

两者的区别可以归为四点。配置方式上，V1 是进程环境变量、V2 是结构体参数。作用域上，V1 是 PE 级全局配置、V2 是 per-devComm 配额，每个 `ElasticBuffer` 持有一个 devComm、各占一份配额（两者的关系在 2.1 节说明）。可观测性上，V1 侧没有回读接口，只能依赖 NVSHMEM 自身输出与 C++ 侧打印；V2 的 `dev_comm` 携带实际资源信息（`src/dev_runtime.cc:1060-1067` 的 dump 可见连接数、signal 数与上下文数）。生命周期上，V1 随 NVSHMEM 的全局 init/finalize，V2 随 devComm 的创建与销毁。此外 V2 还能在内核里按 GPU、CTA、THREAD 三种粒度共享 QP（`src/include/nccl_device/gin/gin_device_common.h:56-60`，`comm.cuh:56-86`），这是 V1 的环境变量配置没有提供的控制维度。

还有一处更隐蔽的差别：资源以什么形式交给 DeepEP。V1 的 QP 数组留在 NVSHMEM 的设备侧全局状态里，DeepEP 没有拿到句柄，而是按 PE 编号与 QP 编号直接算数组下标（`ibgda_get_rc`，`csrc/kernels/legacy/ibgda_device.cuh:77-86` 从 `nvshmemi_ibgda_device_state_d` 的 `globalmem.rcs` 取值），连每 PE 的 RC 数也是从这个内部结构读出的。V2 则把资源封装进 `ncclDevComm_t`，作为 kernel 参数按值传入（`dispatch.cuh:42`），设备侧构造 `ncclGin` 时用 `connectionId`、`contextId` 索引到具体 QP 与 signal 表（`src/include/nccl_device/gin.h:125-129` 的 `ncclGin_C` 字段），DeepEP 不需要知道 QP 数组的内存布局。因此更准确的说法是：V1 是「隐式全局状态 + 内部结构索引」，V2 是「显式上下文 + 公开 API 解析」，而不是简单的「自己申请」与「别人申请」。

把四层差别合起来看，换后端得到的收益有六项，都能在源码或文档里对上：

1. 复用已有 communicator，不必为同一组 rank 再建一套连接与 QP（`README.md:16`、`deep_ep/utils/comm.py:60-64`）。
2. 机内与跨机统一到一段对称内存窗口，LSA 与 GIN 共用寻址基准（`nccl.cu:137-147`）。
3. Team 语义可直接用于选路，`is_nvlink_accessible` 按 Team 判断可达性（`handle.cuh:37-54`）。
4. 连接范围可配（RAIL / FULL），大规模下减少连接数（`nccl.cu:98`、`gin_host.cc:141-155`）。
5. 资源声明式申请与三种共享粒度，QP 可以与 SM 解耦（`nccl.cu:92-98`、`comm.cuh:56-86`）。
6. 部署与规模：不再需要独立安装 NVSHMEM 或配置驱动、GDRCopy（`docs/nvshmem.md:32-61`），只需 NCCL 2.30.4 及以上（`README.md:70`）；README 给出的规模上限提升到 EP2048（`README.md:19`）与这次后端切换属于同一批改动。

代价与边界有三条。零 SM 占用的 RDMA 低延迟 EP 不再支持（`README.md:30`），原因不在 GIN，而在 V2 的低延迟路径改成了内核内发起。必须与 PyTorch 使用同一个 libnccl，`check_nccl_so` 会对运行时库做二进制比对（`deep_ep/__init__.py:46-68`）。旧接口仍在，legacy 方法继续依赖 NVSHMEM（`README.md:82-84`），所以仓库安装时仍会链接它。

因此，后端切换改变的是资源与抽象的归属：对称内存、通信域、连接与 QP 从 NVSHMEM 转到 NCCL 的 communicator 与窗口，I/O 的发起者仍然是 GPU 内核线程。这条判断可以直接用于读后面的代码——2.1 节看 communicator 从哪里来，2.2 节看窗口怎么建，2.5 节看设备侧封装怎么调用。至此第一章说明了通信形态、总体思路、三类场景与两代差异，第二章接着回答一次调用具体怎么跑起来。

---

## 二、从 Python 调用到 GPU 内核：完整代码骨架

这是全文核心章节。上一章说明了「为什么需要专门的库」，本章回答「一次调用具体怎么跑起来」，并按初始化期与调用期两个时机把代码分层。读完本章应能回答：一次 `dispatch` 从 Python 到 GPU 内核经过哪几层、每层消费哪一类 NCCL 能力、哪些步骤只在构造时做一次。DeepEP 对 NCCL 的使用方式与直觉不同：它**不调用 NCCL 的集合通信 API**，而是复用 NCCL 提供的四项底层能力——communicator 句柄、`ncclDevComm` 设备上下文、对称内存窗口与 LSA 指针、GIN 设备侧 API，分别在 2.1、2.2 与 2.5 展开。行文顺序是先用 2.0 给出全链路总览，再按初始化期（2.1、2.2）与调用期（2.3 至 2.6）展开。

### 2.0 全链路总览：PyTorch 调用 DeepEP 完成一次 MoE 通信

在拆解初始化与内核之前，先看官方测试用例 `tests/elastic/test_ep.py`。它不依赖任何模型代码，把一次 MoE 通信压缩成几十行调用，是理解接口边界最短的路径；这段代码同时界定了三方分工：上层提供进程组、路由结果与专家计算，DeepEP 提供缓冲区与两次搬运，GPU 内核承担布局计算与实际收发。

`test_dispatch_combine` 的主干是六步，括号内是 DeepEP 在这一步必须提供的接口：

1. 建进程组。`init_dist`（`deep_ep/utils/envs.py:73-115`）用 `torch.distributed` 建 NCCL 组并绑定当前 GPU。DeepEP 不自己建组，构造时直接把 `ProcessGroup` 传进来（2.1）。
2. 构造 `ElasticBuffer`。这是一次性的资源注册：取 NCCL communicator、申请对称内存、注册窗口、创建 `ncclDevComm` 并配好 QP 与 signal，同时按 `num_max_tokens_per_rank`、`hidden`、`num_experts`、`num_topk` 算出缓冲区大小并固定各区域的地址偏移（2.1、2.2、2.7）。之后所有调用复用这份资源。
3. 调 `dispatch`。传入本 rank 的 `x`、`topk_idx`、`topk_weights`，拿回本 rank 应收的 `recv_x`、`recv_topk_idx`、`recv_topk_weights`，以及 `EPHandle` 与 `EventOverlap`。参数分三类：数据与路由（`x`、`topk_idx`、`topk_weights`）、布局控制（`num_experts`、`expert_alignment`、`do_expand`）、执行控制（`num_sms`、`num_qps`、`async_with_compute_stream`、`handle`），完整签名见 `elastic.py:855-923`（2.3、2.4）。
4. 本地 expert 计算。这一步 DeepEP 不参与，测试里用 `generate_pre_combine_data` 按 token 身份造数据代替。
5. 调 `combine`。把 expert 输出与同一个 `handle` 传回，DeepEP 按 dispatch 记录的源 token、槽位与前缀和反向寻址，送回原 rank 并按 top-k 权重归约，可选叠加 bias（2.5、2.6）。
6. 调 `destroy`。构造时 `explicitly_destroy=True`，资源由显式调用释放，而不是等析构。

调用顺序可以压成四行（省略参数，`expert_forward` 是上层自己的计算，不是 DeepEP 的接口）：

```python
buffer = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=..., hidden=..., num_topk=..., num_experts=...)
recv_x, recv_topk_idx, recv_topk_weights, handle, event = buffer.dispatch(x, topk_idx, topk_weights)
y = expert_forward(recv_x)                      # 上层自己的专家计算，DeepEP 不参与
combined_x, combined_topk_weights, event = buffer.combine(y, handle, topk_weights=recv_topk_weights)
```

`handle` 是这条链路的枢纽：它记录本次接收布局（源 token 编号、槽位索引、rank 与 expert 前缀和、各专家计数），combine 必须用它反向寻址；把它作为 `handle=` 参数传回下一次 dispatch，则可以跳过布局重算与 CPU 同步（`:906-908`），这是推理 decode 的常用形态。

### 2.0.1 从调用反推：库内部要实现哪几块功能

六步调用对应六块彼此独立的实现，本章后续小节正好逐块展开。读后面的源码时，可以先回到这张表确认当前在看哪一块。

| 功能块 | 上层看到的形式 | 内部要解决的问题 | 章节 |
|--------|----------------|------------------|------|
| 资源注册 | `ElasticBuffer(...)` 构造 | 取 communicator、申请对称内存、注册窗口、创建 devComm 与 QP，并固定缓冲区布局 | 2.1、2.2、2.7 |
| 路由搬运 | `dispatch(...)` | 统计各 rank/expert 接收量、算前缀和、分配槽位、按 NVLink 或 RDMA 分流 | 2.3、2.4 |
| 反向归约 | `combine(...)` | 用 `recv_src_metadata` 反解源 token、两级归约、叠加 bias | 2.6 |
| 布局载体 | `EPHandle` | 跨两次调用保存布局，支持缓存复用 | 2.6 |
| 内核生成 | 首次调用时的编译 | 按运行期参数特化模板、编译成 CUBIN、缓存并启动 | 2.3 |
| Python 接口 | `deep_ep/buffers/elastic.py` | 参数校验、SM/QP 估算、与 PyTorch 的 tensor、流和事件对接 | 2.1、2.3 |

这张表也解释了为什么 DeepEP 不是一个普通的通信算子：上层只调用两次搬运，库却必须自己完成资源注册、布局计算与内核生成，否则无法把逐 token 的路由映射成固定偏移的收发。

训练与推理的调用序列不同。训练 forward 是「路由 → dispatch → 专家 → combine」，反向时两者对调：dispatch 的反向是 combine，combine 的反向是 dispatch（`README.md:207-252`）。推理 decode 用缓存 handle 复用上次布局、跳过 CPU 同步，序列是「dispatch（带 cached handle）→ 专家 → combine」（`README.md:289-328`）。测试用例里 `test_dispatch_combine`（`tests/elastic/test_ep.py`）把这些参数组合成可运行的矩阵，是核对调用方式最直接的入口。

接入方式是显式的，没有 hook。DeepEP 不是 `nn.Module`，也没有注册在模块或张量上的回调（`register_forward_hook`、`tensor.register_hook` 等），因为它是计算层之外的通信层，没有可供挂载的 forward。上层模型的做法是 import、构造 buffer、在前向里调用 dispatch 与 combine；gate 与专家计算仍由模型自己完成。分工可以概括为：模型负责算路由、算专家、管理训练或推理的调度，DeepEP 负责按路由搬运 token，并在 combine 时按原路由回收归约。

### 2.0.2 代码地图：四类文件与三种执行位置

在展开实现层的调用链之前，先给出一张代码地图。V2 的代码分布在四个位置：Python 包负责接口与策略；`deep_ep/include/deep_ep/` 下随包分发的设备侧头文件负责布局计算与数据搬运，是真正发起通信的地方；`csrc/` 负责构造资源、拼源码与启动内核；`tests/` 提供可运行的最小示例。下表按这四类列出关键文件与职责，读表时注意「设备侧头文件」一行：其余位置都在为它准备资源或启动它。

| 位置 | 关键文件 | 职责 |
|------|---------|------|
| Python 接口 | `deep_ep/buffers/elastic.py` | `ElasticBuffer` 与 `EPHandle`：参数整理、SM/QP 计算、handle 生命周期（2.1、2.3、2.6） |
| | `deep_ep/utils/comm.py` | 取得、复用或自建 NCCL communicator（2.1） |
| | `deep_ep/utils/event.py`、`math.py`、`gate.py`、`refs.py` | 流事件、FP8 转换、测试路由与参考实现，不参与通信 |
| 设备侧头文件 | `deep_ep/include/deep_ep/common/handle.cuh` | `NCCLGin` 封装：Team 判定、LSA 指针、put/get/signal（2.5） |
| | `common/comm.cuh` | `gpu_barrier` 与 `get_qp_mode`：到达保证、QP 分配（2.5） |
| | `common/layout.cuh`、`common/ptx.cuh` | 缓冲区布局与 slot 地址、TMA 与 PTX 指令封装（2.4） |
| | `impls/dispatch.cuh`、`impls/combine.cuh` | dispatch 与 combine 内核：计数、前缀和、搬运、反向路由（2.4、2.6） |
| | `impls/hybrid_*.cuh`、`impls/*_epilogue.cuh` | hybrid 模式的混合路径与 copy/reduce 收尾 |
| 宿主侧 runtime | `csrc/elastic/buffer.hpp` | `ElasticBuffer` runtime：构造四步、参数校验、启动内核（2.2、2.3） |
| | `csrc/kernels/backend/nccl.cu` | `NCCLSymmetricMemoryContext`：devComm、窗口、LSA 指针（2.2） |
| | `csrc/kernels/backend/symmetric.hpp` | 三种对称内存实现（2.7） |
| JIT | `csrc/kernels/elastic/*.hpp` | 每个内核对一个 `*Runtime`：拼源码、build、launch（2.3） |
| | `csrc/jit/compiler.hpp`、`handle.hpp`、`launch_runtime.hpp` | 缓存、nvcc 编译、CUBIN 加载与启动（2.3） |
| 测试 | `tests/elastic/test_ep.py` 等 | 可运行的最小调用与正确性校验 |
| V1（不展开） | `csrc/legacy/`、`csrc/kernels/legacy/`、`deep_ep/buffers/legacy.py` | 仅在 2.8 节作为对照出现 |

与通信直接相关的是设备侧头文件中的两处——`common/handle.cuh` 把 NCCL 的设备侧 API 包成「按目标 rank 自动选路」的接口，`impls/dispatch.cuh` 与 `impls/combine.cuh` 负责布局计算与实际搬运；`csrc/` 与 Python 层都不参与数据搬运。初读时把注意力放在这两处即可。

目录里同时存在 `.py`、`.hpp`/`.cu`、`.cuh` 三类文件，它们大体对应三个不同的执行位置。`.py` 运行在 Python 解释器，负责用户接口与策略：参数整理、SM 与 QP 计算、`EPHandle`、与 PyTorch 的 tensor、流和事件对接。`.hpp` 与 `.cu` 是宿主侧 C++，由 `setup.py` 编译进 `deep_ep._C`（`setup.py:100-127` 列出来源，`:207` 创建 `CUDAExtension`）：pybind 绑定、`ElasticBuffer` runtime、JIT 编译器、NCCL 与 NVSHMEM 适配都在这里，运行在 CPU，负责构造资源、校验参数、拼源码与启动内核。

`.cuh` 则是另一类：它是 CUDA 头文件，本身不是编译单元，只能被 `#include` 进 `.cu` 或 `.cpp` 后参与编译。V2 把它随包分发（`setup.py:201-205` 的 `package_data`），由 JIT 生成的 `.cu` 在运行期包含它、经 nvcc 编译成 CUBIN，因此内核能按运行期配置特化，而不是在安装期定型。这批头文件多数只含在设备上编译与执行的实体（`__global__` 内核、`__device__` 函数、PTX 内联）：`__global__` 函数由 host 启动，但函数体只生成设备机器码，host 侧只提交启动请求（2.3 节的 `cudaLaunchKernelExC`、`cuLaunchKernel`）；`__device__` 函数更严格，只能被设备代码调用。但 `layout.cuh` 是反例：它的布局结构与偏移计算带 `__host__ __device__` 限定（`deep_ep/include/deep_ep/common/layout.cuh:252-311`、`:202-209`），宿主侧 `csrc/elastic/buffer.hpp:9` 也包含它来算缓冲区大小（`:586-601`）。所以「设备侧」由函数限定符和编译阶段决定，不能从 `.cuh` 后缀推出。

三者构成一条单向调用链：Python 经 pybind 进入 C++ runtime；runtime 让 `*Runtime::generate` 拼出一段包含 `.cuh` 的源码；`jit::compiler` 用 nvcc 把它编译成 CUBIN；`jit::launch_kernel` 启动内核；内核在 GPU 上执行，并直接调用 NCCL 的设备侧 API。这样分层不是为了语言多样，而是三件事各自只能在对应位置完成：Python 不能直接写 CUDA 或调用 CUDA Driver API；C++ 宿主代码不能做 GPU 并行计算；CUDA 设备代码不能管理 Python 对象与资源生命周期。另一个原因是 V2 需要按运行期配置特化内核，设备代码必须以源码形式保留，安装期不能预先编译成 `.so`，这正是 `.cuh` 与 V1 的 `.cu` 分开存放的原因。

`deep_ep._C` 不是一个以 `.C` 结尾的源文件，而是 Python 的扩展模块名：`deep_ep` 是包名，`._C` 是包内的子模块，安装后对应一个共享库 `_C.cpython-3xx-x86_64-linux-gnu.so`（Linux）或 `.pyd`（Windows）。`_C` 这个命名是 Python 扩展的惯例，表示「底层实现」，PyTorch 自己的 `torch._C` 也是同一命名方式；`CUDAExtension(name='deep_ep._C', ...)`（`setup.py:207`）只是让 setuptools 把编译产物装成这个名字，`comm.py:8` 的 `import deep_ep._C as _C` 就是导入它。

它承载的是三类文件中的宿主侧部分，内容全部运行在 CPU：pybind 绑定、`ElasticBuffer` runtime、JIT 启动器与编译器、NCCL 与 NVSHMEM 适配。它不含 dispatch 与 combine 内核，那些内核在运行期由 `.cuh` 编译成 CUBIN，再由 `_C` 里的启动器加载执行。

### 2.0.3 阅读顺序与调用链时机

前面从上层视角看了调用顺序，这里转到源码：先给一条按文件展开的阅读顺序，再用一张表把调用链按「初始化期」与「调用期」拆开。

如果不想从头读到尾，可以按下面六步建立框架，每一步都能独立验证：

1. 先跑 `tests/elastic/test_ep.py`，看 `test_dispatch_combine`（`:59`）如何构造 buffer、生成路由、调用 `dispatch`/`combine` 并校验结果（`:65-76`），先建立「输入什么、输出什么」的直觉。
2. 读 `deep_ep/buffers/elastic.py` 的 `__init__` 与 `dispatch`，看 Python 层如何取 communicator（`:301`）、算 SM 与 QP、构造并返回 `EPHandle`（2.1、2.3）。
3. 读 `csrc/elastic/buffer.hpp` 的构造函数与 `csrc/kernels/backend/nccl.cu`，看构造期四步如何产出 `dev_comm` 与 `window`（2.2）。
4. 读 `csrc/kernels/elastic/dispatch.hpp`，看 `generate → build → launch` 如何把模板参数变成一次内核启动（2.3）。
5. 进入 `deep_ep/include/deep_ep/impls/dispatch.cuh`，按计数、前缀和、搬运三个阶段读内核（2.4）。
6. 回到 `common/handle.cuh` 与 `common/comm.cuh`，确认内核里的 `gin.put`、`get_sym_ptr`、`gpu_barrier` 各自映射到哪个 NCCL API（2.5），最后用 `combine.cuh` 与 `EPHandle` 收尾（2.6）。

这条路径与本章节序一致：2.1 → 2.2 → 2.3 → 2.4 → 2.5 → 2.6。只关心「数据怎么发出去」时，第 5、6 步是重点；只关心「资源怎么准备好」时，第 2、3 步足够。

下面这张表以 `dispatch` 为样本列出调用链，回答「哪些步骤属于哪个时机」这一阅读主线，其中「时机」一列区分初始化期与每次调用期，这是避免把不同阶段的调用误读成连续流程的关键。`combine` 复用第 1、2 步的同一批产物，第 3 至 6 步是结构对称的另一条分支：入口换成 `ElasticBuffer.combine`、内核换成 `combine.cuh`，差异集中在 2.6 节。

| 步骤 | 时机 | 入口 | 产物 |
|------|------|------|------|
| 1. 取得 NCCL communicator | `ElasticBuffer` 构造 | `get_nccl_comm_handle`（`deep_ep/utils/comm.py:42`） | `NCCLCommHandle` |
| 2. 建设备上下文、对称内存、窗口 | `ElasticBuffer` 构造 | `NCCLSymmetricMemoryContext`（`csrc/kernels/backend/nccl.cu:62`） | `dev_comm` / `window` / `nvl_window_ptrs` |
| 3. Python 层参数整理 | 每次 `dispatch` | `ElasticBuffer.dispatch`（`deep_ep/buffers/elastic.py:855`） | `runtime.dispatch` 的入参 |
| 4. C++ 层启动准备 | 每次 `dispatch` | `ElasticBuffer::dispatch` → `launch_dispatch`（`csrc/elastic/buffer.hpp:702`、`csrc/kernels/elastic/dispatch.hpp:141`） | `DispatchRuntime::Args` |
| 5. JIT 生成、编译、启动 | 每次 `dispatch` | `generate` → `build` → `launch`（`dispatch.hpp:227-229`） | 特化后的 CUDA 内核 |
| 6. GPU 内核执行 | 每次 `dispatch` | `dispatch_impl`（`deep_ep/include/deep_ep/impls/dispatch.cuh:32`） | 接收缓冲区 + `EPHandle` |

第 1、2 步只在 `ElasticBuffer` 构造时执行一次，产物被后续所有调用复用；第 3 至 6 步每次 `dispatch` 或 `combine` 都重复，其中第 5 步有编译缓存，并非每次都真的重新编译。下表之后的调用链按层级展开，箭头表示调用关系而非时间上的连续执行，读图时重点看第 1、2 步的产物（`dev_comm`、`window`）如何在第 4、6 步被当作参数传入。

```
ElasticBuffer.dispatch()                     deep_ep/buffers/elastic.py:855
  → self.runtime.dispatch(...)              :976  （pybind 绑定见 csrc/elastic/buffer.hpp:1364）
    → ElasticBuffer::dispatch()             csrc/elastic/buffer.hpp:702
      → launch_dispatch(...)                :980 → csrc/kernels/elastic/dispatch.hpp:141
        → DispatchRuntime::generate(args)   :227  生成模板实例化源码
        → jit::compiler->build("dispatch")  :228  NVCC 编译生成 CUBIN 并加载
        → DispatchRuntime::launch(...)      :229  启动内核
          → dispatch_impl<...>()            deep_ep/include/deep_ep/impls/dispatch.cuh:32
            → handle::NCCLGin::put / put_value / get_sym_ptr
              → ncclGin::put（NCCL 设备侧 GIN API）
```

Python 与 C++ 两层只做参数整理与启动准备，真正的通信动作全部发生在 GPU 内核里；Host 侧不再参与单次通信的数据搬运。下面按时机分节，先看初始化期。

### 2.1 初始化期：取得 NCCL communicator

上一节总览的第 1 步是取得 communicator，本节回答「DeepEP 手里为什么要有 `ncclComm_t`、它从哪里来」。这个问题从 1.4 节「V1 完全没有 `ncclComm_t`、V2 却重度依赖」的对比引出，1.4 节还说明了复用为什么是默认路径，本节给出三条分支的判断细节：`ncclComm_t` 是 NCCL communicator 的句柄类型，也是后续 `ncclDevCommCreate`、`ncclCommWindowRegister` 等底层 API 的必需参数，而不是用来发起 `ncclAllReduce` 之类集合操作的。读完本小节应能回答：三条获取分支的触发条件、复用与自建在生命周期上的差别、以及哪些情况会强制自建。

在进入第一步之前，先交代 `ElasticBuffer` 这个对象，因为它与 communicator、devComm 的对应关系容易被误解。`ElasticBuffer` 不是单纯的缓冲区，而是 Python 侧对「一份通信资源 + 一套 MoE 通信接口」的封装：构造时取 communicator（`elastic.py:301`）、按配置算出缓冲区大小、分配对称内存（纯 GPU，或 GPU 与 CPU 混合的弹性内存，后者是名字中 elastic 的由来，见 2.7 节）、注册窗口、创建 devComm（`csrc/elastic/buffer.hpp:107-114` → `nccl.cu:108`），之后通过 `dispatch` / `combine` 使用（`elastic.py:855`、`:1046`）。一个 `ElasticBuffer` 持有一个 `ncclDevComm_t`；同一个 communicator 上可以建多个 buffer（例如不同 hidden 或 topk 的配置），它们共享 communicator，但各自拥有 devComm、窗口与对称内存，QP 与 signal 配额也各算一份。释放时 `finalize` 先注销窗口再销毁 devComm（`nccl.cu:155-163`）。README 的示例通常全局只建一个并按需复用（`README.md:140-146`），这也是 `README.md:29` 提示 V2 缓冲区占用比 V1 更大的原因之一：一份 buffer 对应一整套设备侧资源。

实际使用中，一个 EP 通信组通常只建一个 `ElasticBuffer`：README 的示例全局维护一个 `_buffer`，按 group 与所需大小复用（`README.md:140-146`）。出现多个 buffer 的情况有两类。第一类是通信域本身被切开，例如模型同时有多个 EP 组，或 PP、CP 使用不同的 process group，这时每个 group 各有一个 communicator 与一个 buffer，彼此在通信域上独立。第二类是同一个 group 下需要不同的缓冲区配置，例如不同 hidden 或 topk 的层共用一组 rank，或额外申请一块 Engram 用的内存，这时多个 buffer 共享同一个 communicator（`get_nccl_comm_handle` 命中缓存，`deep_ep/utils/comm.py:55-58`），但各自创建 devComm、窗口与对称内存。第二类并不等于「互不相干」：`ncclDevCommCreate` 内部是集合操作（`src/dev_runtime.cc:1520-1546` 的 group start / join / end），要求 communicator 内所有 rank 以相同顺序创建相同数量的 devComm；每个 buffer 又各占一份 QP 与 signal 配额，这也是多 buffer 会成倍增加资源占用的原因。

把这些对象按归属列出来，层级会更清楚。PyTorch 的 `ProcessGroup` 在最上层；每个 group 对应一个 NCCL communicator，由 `get_nccl_comm_handle` 取得或创建（`deep_ep/utils/comm.py:42-75`），同一 group 的多个 buffer 共享它；communicator 之下是 `ElasticBuffer`，每个 buffer 有自己的 C++ runtime 与 `NCCLSymmetricMemoryContext`（`csrc/elastic/buffer.hpp:107-114`）；devComm、窗口与对称内存都挂在这个 context 上，属于 buffer 级资源而不是 communicator 级资源。两个通信组之间没有任何共享。下图以两个 group 为例，同组内画了一个可选的第二个 buffer：

```
Group A（PyTorch ProcessGroup）
└── communicator A  ncclComm_t              ← 每个 group 一个，同组多个 buffer 共享
    ├── ElasticBuffer A1
    │   └── _C.ElasticBuffer（C++ runtime）
    │       └── NCCLSymmetricMemoryContext
    │           ├── ncclDevComm_t  dev_comm  ← ncclDevCommCreate（nccl.cu:108）
    │           ├── ncclWindow_t   window    ← ncclCommWindowRegister（nccl.cu:140）
    │           └── SymmetricMemory          ← GPU 或 GPU + CPU
    └── ElasticBuffer A2（可选，同组不同配置）
        └── …（复用 communicator A，另建一份 devComm / window / 内存）

Group B（PyTorch ProcessGroup）
└── communicator B  ncclComm_t
    └── ElasticBuffer B1
        └── …（与 Group A 完全独立）
```

判断一份资源属于谁，看它挂在哪一层——communicator 跟 group 走，devComm、窗口与对称内存跟 buffer 走。因此同一 group 再加一个 buffer，会多出一份 devComm 与窗口以及相应的 QP、signal 配额，但不会新建 communicator；换一个 group，则连 communicator 也是新的。生命周期同样按层划分：communicator 由 `NCCLCommHandle` 管理，复用时 `managed=False` 表示不负责销毁（`comm.py`）；buffer 的资源由 `NCCLSymmetricMemoryContext::finalize` 释放，先注销窗口、再销毁 devComm、最后释放对称内存（`nccl.cu`）；`explicitly_destroy` 决定是否在 Python 侧显式调用 `destroy()`。

V2 的获取逻辑集中在 `get_nccl_comm_handle`（`deep_ep/utils/comm.py:42-75`），有三条分支。下面这段代码要重点看 `:57`、`:62` 与 `:66-74` 三个判断点：`comm.py` 的参数 `group` 是 PyTorch 的 `ProcessGroup`（`torch.distributed` 中一组 rank 的通信组）。`group._get_backend(torch.device('cuda'))`（`:61`）取到该组的 NCCL 后端对象，`backend._comm_ptr()`（`:63`）则是这个对象上的一个 **getter**：getter 指只读取对象内部状态、不改变状态的访问器方法，这里它把后端内部保存的 `ncclComm_t` 转成 Python 整数返回，调用一次只是取一个地址，不建链、不分配资源，也不增加引用计数。返回「裸指针」有两层含义：一是它是整型地址而非封装对象，没有所有权语义，communicator 仍归 `ProcessGroup` 所有，所以 `comm.py:63` 构造 `NCCLCommHandle(..., managed=False)`，表示 DeepEP 不负责销毁它，一旦 `ProcessGroup` 先析构，这个地址就失效；二是方法名带下划线，属于 PyTorch 的私有接口，不承诺跨版本稳定，因此 `comm.py:62` 先用 `hasattr` 探测，缺失时退回自建分支。

```python
# 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/utils/comm.py:55-75 原文，未省略
    # Check cache hit
    global _storage
    if not force_new_comm and group in _storage:
        # 笔记：分支 1，同一 ProcessGroup 已建过句柄时直接复用，_storage 定义于 comm.py:39
        return _storage[group]

    # New PyTorch has such API
    backend = group._get_backend(torch.device('cuda'))
    if not force_new_comm and hasattr(backend, '_comm_ptr') and int(os.getenv('EP_REUSE_NCCL_COMM', '1')):
        # 笔记：分支 2，复用 PyTorch 已建好的 communicator；managed=False 表示不交由 DeepEP 销毁
        _storage[group] = NCCLCommHandle(backend._comm_ptr(), False)
        return _storage[group]

    # For old PyTorch, we have to recreate a NCCL comm
    # 笔记：分支 3，各 rank 用 all_gather_object 汇集 rank 0 生成的 unique ID，再各自 ncclCommInitRank
    nccl_unique_ids = [None, ] * group.size()
    dist.all_gather_object(nccl_unique_ids, _C.get_local_nccl_unique_id(), group)
    root_unique_id = nccl_unique_ids[0]

    # Create a new communicator
    # 笔记：强制新建时改用时间戳作缓存键，避免覆盖已有的 group 缓存
    key = time.time_ns() if force_new_comm else group
    _storage[key] = NCCLCommHandle(
        _C.create_nccl_comm(root_unique_id, group.size(), group.rank()), True)
    return _storage[key]
```

分支 2 是主路径，`managed=False` 表示 DeepEP 不负责销毁；分支 3 才调用 `csrc/kernels/backend/nccl.cu:20-41` 的 `get_local_unique_id`（内部 `ncclGetUniqueId`，`:22`）与 `create_nccl_comm`（内部 `ncclCommInitRank`，`:37`），`managed=True` 表示由 `NCCLCommHandle.__del__` 负责销毁。生命周期的差别写在 `comm.py:11-37`：`NCCLCommHandle.__init__`（`:21-24`）把 `self.destroy` 绑定到 `_C.destroy_nccl_comm`，`__del__`（`:26-28`）仅在 `managed` 为真时调用它，最终落到 `nccl.cu:43-47` 的 `ncclCommAbort`。另外 `EP_REUSE_NCCL_COMM` 默认值是 `'1'`（`:62`），即默认开启复用。

触发分支 3 有两种情况：PyTorch 没暴露 `_comm_ptr` 或 `EP_REUSE_NCCL_COMM=0`；以及 `ElasticBuffer.__init__` 传入 `force_new_comm=num_cpu_bytes > 0`（`deep_ep/buffers/elastic.py:301`），即启用了 CPU 弹性内存段时必须新建通信器，该参数的语义在 2.7 节回扣。

至此初始化期的第一项资源就绪；下一步要用这个句柄向 NCCL 申请设备侧资源，2.2 节接着说明。

### 2.2 初始化期：设备上下文、对称内存与窗口注册

上一节拿到 communicator，本节回答「有了句柄之后还要准备哪些资源、按什么顺序准备」。它从 2.1 节的结论引出：communicator 只是控制面句柄，GPU 内核还不能直接用它发 RDMA。读完本小节应能回答：构造 `NCCLSymmetricMemoryContext` 的四步各自依赖什么、每步产出的字段被谁消费、以及 GIN 需求参数从哪里来。1.4 节说明了 V2 为何只需一个已有的 communicator，GIN 需求参数的来源就在第 1 步展开。

**先补三个前置问题。** 2.1 节说 communicator 只是控制面句柄，这句话需要展开。

第一，`ncclComm` 里存的是什么。这个结构（`src/include/comm.h:523-797`）包含 rank 与总 rank 数、节点与本地 rank 映射、拓扑（`topo`）、channel 规划（`channels`）、每个 peer 的连接载体、proxy 连接（`gproxyConn`）、网络插件上下文（`netContext`/`ginContext`）以及通信域标识（`magic`、`commHash`）。这些都是 Host 进程内的 C++ 对象，指针只在 Host 地址空间有效。**QP 不是它的公开字段**：NCCL 把 QP 交给网络 transport/插件按连接创建和管理，`ncclComm` 只通过 channel/peer 间接引用这些资源；DeepEP 真正要用的 GIN 上下文（QP 挂在这些 context 上）是在第 1 步用 `reqs.ginContextCount` 向 `ncclDevCommCreate` 申请的（`nccl.cu:92`）。

第二，为什么 Host 侧信息不够。三个限制：其一，内核运行在 GPU 上，只能读 device 可见的地址，Host 结构体的地址对它无效；其二，MoE 要把 token 写进对端缓冲区，而各进程用 `cudaMalloc` 得到的虚拟地址通常互不相同，网卡也不能访问未注册的内存，必须让各 rank 分配同布局的内存并注册，内核才能用「窗口基址 + 偏移」或对端 LSA 指针算出目标地址；其三，这次调用有多少 token、每个 token 去哪个 rank，要等 `topk_idx` 进入内核才知道，Host 预先算不出。于是「资源句柄」在构造期做成 device 可读的形式，「布局」留到内核里现算（2.4）。

第三，这几步各自产出什么。`ncclDevCommCreate`（`src/dev_runtime.cc:1502`）把 Host 侧资源投影成 `ncclDevComm_t`：rank/nRanks、LSA 域大小、窗口表、GIN 句柄与 signal 表、barrier handle 等（`src/include/nccl_device/impl/comm__types.h:27-66`），内核按值拿到它（`dispatch.cuh:42`），里面全是 device 指针与计数。对称内存保证同一偏移在各 rank 上是同一逻辑位置（`csrc/kernels/backend/symmetric.hpp`）。窗口注册（`ncclCommWindowRegister`，`src/dev_runtime.cc:1333`）把这段内存登记给 NCCL，返回 `ncclWindow_t`；随后用 `ncclGetLsaDevicePointer` 逐 peer 取出 LSA 指针（`nccl.cu:141-147`）。此后 `gin.put` 只需窗口、偏移与目标 rank，NVLink 路径则直接用 LSA 指针做 TMA store（2.5）。

补充一点调用语义：**这一步不是两边同时初始化**。是 DeepEP 调用 NCCL 的集合 API，NCCL 在调用内部完成资源分配与跨 rank 协商，DeepEP 同步等它返回；DeepEP 侧没有后台线程参与这件事。NCCL 内部的结构是「登记需求、之后统一执行」，链条分三步：

1. `ncclDevCommCreate`（`src/dev_runtime.cc:1502`）只做参数校验，把深拷贝后的 `reqs` 放进 `comm->devrState.commCreateTaskQueue`（`src/include/dev_runtime.h:73`），然后走 `ncclGroupEndInternal`。
2. group 结束时，`ncclCommGroupRegisterSymmetric`（`src/group.cc:255-278`）从队列取出任务，调用 `ncclDevrCommCreateInternal`（`src/dev_runtime.cc:1078`）真正分配 GIN 上下文、signal 表并填 `ncclDevComm_t`。
3. `asyncJobLaunch`（`src/group.cc:469-505`）在单任务时直接同步执行，多任务时起线程并 join，所以 `ncclDevCommCreate` 返回时资源已经就绪。

「等待」发生在与对端同步的地方，而不是等 DeepEP 再补信息：`ncclGinConnectOnce`（`src/gin/gin_host.cc:80`）用 `bootstrapAllGather` 交换每个 rank 的 GIN 设备数与连接句柄（`:131`、`:165`）；窗口注册同样是集合调用、内部带 barrier（`nccl.cu:136-137` 的注释即此意）。所以所有 rank 必须以相同顺序、相同参数调用这些接口，否则会卡在集合点——这也是 `ElasticBuffer` 构造必须在所有 rank 上以相同配置执行的原因。

拿到 communicator 后，`ElasticBuffer.__init__` 构造 C++ runtime（`deep_ep/buffers/elastic.py:346-354`），后者在 `csrc/elastic/buffer.hpp:107-114`（创建语句在 `:111-114`）创建 `NCCLSymmetricMemoryContext`。这个构造函数（`csrc/kernels/backend/nccl.cu:62-148`）是 DeepEP 与 NCCL 衔接最密集的一段，按真实执行顺序分四步。之所以必须分成四步，是因为存在一条时序依赖链：设备上下文要靠 communicator 查询能力后才能声明；通信域划分排在 `ncclDevCommCreate` 之后执行，但查询本身用的是 Host 侧 communicator（`ncclTeamLsa(comm)`，`nccl.cu:111`），并不依赖设备上下文；内存分配要按域的大小决定形态；窗口注册又必须等内存就绪并让全体 rank 同步，最后才能逐 peer 取 LSA 指针。下表给出这条依赖链的总览，读表时关注「依赖」一列，它解释了为什么不能把四步合并成一次调用。

| 步骤 | 依赖 | 主要产物 |
|------|------|---------|
| 1. 查询能力、声明 GIN 需求 | `comm` 句柄 | `reqs` → `dev_comm` |
| 2. 划分物理域与逻辑域 | 时序上排在 `dev_comm` 之后，查询用 `comm` | `num_scaleout_ranks` / `num_scaleup_ranks` / `is_scaleup_nvlink` |
| 3. 分配对称内存 | 逻辑域大小、CPU 段字节数 | `symmetric_memory->ptr` |
| 4. 注册窗口并取 LSA 指针 | 对称内存、全体 rank 同步 | `window` / `mapped_window_ptr` / `nvl_window_ptrs` |

四步是单向依赖的构造过程，前一步的产物恰好是后一步的输入；因此它们只在 `ElasticBuffer` 构造时执行一次，2.3 节开始的每次 `dispatch` 直接消费第 1、4 步产出的句柄。

**第 1 步：查询能力并声明 GIN 需求。** 第 1 步先确认当前 NCCL 是否具备 GIN 能力，再把 DeepEP 需要的 QP、signal、连接类型等参数写进 `reqs`。下面这段代码要重点看 `:86` 的开关条件、`:92-98` 的六项需求字段，以及末尾 `:108` 的 `ncclDevCommCreate`。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/backend/nccl.cu:82-108 原文，未省略
    // Initialize NCCL device communicator
    // 笔记：两个 INITIALIZER 宏来自 NCCL core.h:161-166 与 :118-141，用于把结构体清零并填入 magic/version/默认值
    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));
    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    // 笔记：仅多 rank 且未设 EP_DISABLE_GIN 时申请 GIN 资源；NCCL_CHECK 定义于 common/exception.cuh:84-94
    if (num_ranks > 1 and get_env("EP_DISABLE_GIN", 0) == 0) {
        EP_HOST_ASSERT(
            // 笔记：hybrid 模式查 railedGinType（RAIL 连接能力），direct 模式查 ginType（FULL 连接能力）
            (allow_hybrid_mode ? props.railedGinType : props.ginType) != NCCL_GIN_TYPE_NONE and
            "NCCL GIN is unavailable. This is usually due to a network configuration issue, "
            "such as `allow_hybrid_mode=0` (disable direct RDMA kernels) in multi-plane network.");

        reqs.ginContextCount = num_allocated_qps;
        reqs.ginExclusiveContexts = true;
        reqs.ginQueueDepth = kGinQPDepth;
        reqs.ginTrafficClass = sl_idx;
        // Customized RDMA barrier needs extra signals
        // 笔记：信号数按 num_ranks + 4 申请，其中前 num_ranks 个给 barrier，后 4 个给 PP，详见 2.5 节
        reqs.ginSignalCount = num_ranks + 2 * 2;
        reqs.ginConnectionType = allow_hybrid_mode ? NCCL_GIN_CONNECTION_RAIL: NCCL_GIN_CONNECTION_FULL;
    }
// 笔记：:100-106 是条件编译，按 NCCL 版本决定按运行时结构体大小还是按编译期大小分配 dev_comm
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    reqs.useRuntimeVersion = true;
    dev_comm.ptr = malloc(props.devCommRuntimeVersionSize);
#else
    EP_HOST_ASSERT(NCCL_VERSION_CODE == nccl_runtime_version and "Prior to NCCL 2.31, NCCL compile-time and runtime versions must be the same. Please re-compile DeepEP.");
    dev_comm.ptr = malloc(sizeof(ncclDevComm_t));
#endif
    EP_HOST_ASSERT(dev_comm.ptr != nullptr);
    // 笔记：把 reqs 交给 NCCL 建立设备侧上下文；声明见 src/include/nccl_device/core.h:195-196
    NCCL_CHECK(ncclDevCommCreate(comm, &reqs, static_cast<ncclDevComm_t*>(dev_comm.ptr)));
```

这一步不搬运任何数据，只把「需要多少个 GIN 上下文、多少 signal、多深的队列、什么连接类型」告诉 NCCL，由 `ncclDevCommCreate` 生成内核可用的 `dev_comm`。

其中几个关键配置与来源值得留意：两个 `INITIALIZER` 宏（NCCL `core.h`）会写入结构体 magic 与版本号，避免手写初始化出错；2.31 及以上版本的 NCCL 支持按运行时 `devCommRuntimeVersionSize` 分配 `dev_comm`，减少版本强绑定。参数来源上，`num_allocated_qps` 由 Python 侧按 `allow_hybrid_mode` 与网卡原子能力自动推算（默认取 17 / 65 / 129），`kGinQPDepth = 1024` 为编译期队列深度，`sl_idx` 为 RDMA service level 索引；`allow_hybrid_mode` 决定 `ginConnectionType` 取 `RAIL`（仅与同 rail 对端建链，显著减少大规模集群连接数）还是 `FULL`（全互联建链）。

**第 2 步：划分物理域与逻辑域。** 第 1 步只声明了资源需求，还没回答「哪些 rank 之间是 NVLink、哪些要走 RDMA」，因此第 2 步用 `ncclTeamLsa(comm)` 查询物理 NVLink 域大小，再按 `allow_hybrid_mode` 确定逻辑域划分：hybrid 模式下 `num_scaleout_ranks = num_rdma_ranks`、`num_scaleup_ranks = num_nvl_ranks`；direct 模式下把全体 rank 视作单个 scaleup 域、`num_scaleout_ranks = 1`；并用 `is_scaleup_nvlink` 标记 scaleup 域是否恰好等于物理 NVLink 域。这一划分直接决定 2.3 节选择 `dispatch.cuh` 还是 `hybrid_dispatch.cuh`。

**第 3 步：分配对称内存。** 域划分完成后，内存形态才能确定：CPU 段是否存在、hybrid 模式下要映射几个 rank 的 CPU 段，都依赖第 2 步的 `num_scaleup_ranks`。`nccl.cu` 调用 `symmetric::alloc`（`csrc/kernels/backend/symmetric.hpp`），按 CPU 段字节数选择三种实现之一（详见 2.7 节）。最基础的 `GPUSymmetricMemory` 直接封装 `ncclMemAlloc`，同时校验分配大小与返回地址均满足 `2 MB`（`2097152` 字节）对齐——这是后续窗口注册与跨 rank 统一地址换算的前提。

**第 4 步：注册窗口并取 LSA 指针。** 内存就绪后，最后一步由 `ncclCommWindowRegister`（集合操作，内部自带跨 rank 同步）把这段对称内存注册为全局共享窗口 `ncclWindow_t`（带 `NCCL_WIN_STRICT_ORDERING` 标志保证严格顺序），随后调用 `ncclGetLsaDevicePointer` 分别取出本 rank 基准地址 `mapped_window_ptr` 与 LSA 域内各 peer 的窗口基址表 `nvl_window_ptrs[i]`（详见 `csrc/kernels/backend/nccl.cu:134-147`）。

两个核心 NCCL API 分工明确，下表对照其职责。

| API | 声明位置 | 作用 |
|-----|---------|------|
| `ncclCommWindowRegister` | `src/nccl.h.in` | 把对称内存注册为 window；内部跨所有 rank 做 bootstrapBarrier，是集合操作 |
| `ncclGetLsaDevicePointer` | `src/include/nccl_device/core.h` | 返回本进程 VA 空间中指向 LSA 域内第 i 个 GPU 该窗口的指针 |

注册建立全局对称 VA 视图，将同域各 peer 的物理段映射进本进程虚拟地址空间；取指针则把视图转化为设备侧可直接参与地址算术的具体指针。到这四步结束，初始化期完成：设备侧拿到了 `dev_comm`、`window` 以及机内各 peer 的窗口基址。后面每次 `dispatch` 都复用这些资源，2.3 节接着进入调用期。

### 2.3 调用期：从 `dispatch()` 到内核启动

上一节把初始化期资源准备完毕，本节回答「每次调用时 Host 侧做了什么、内核是怎么被编译出来的」。它从 2.2 节的结论引出：控制面只需一次，调用期只做参数整理与启动。读完本小节应能回答：Python 层整理哪些参数、C++ 启动器如何填 `Args`、JIT 三步各自由哪个文件实现、以及运行期才知道的信息如何变成编译期常量。1.4 节说明了改成 JIT 的动机与代价，本节把这条链路从头走到尾。

现在进入每次调用的路径。Python 侧 `ElasticBuffer.dispatch`（`deep_ep/buffers/elastic.py:855-1033`）先做参数整理：自动推断 SM 与 QP 数（`:926-930`，未指定时调用 `get_theoretical_num_sms` / `get_theoretical_num_qps`，并断言 `num_qps <= self.num_allocated_qps`）、解包 FP8 的 `(x, sf)`（`:932-933`，FP8 是 8 位浮点格式，输入为「数据张量 + SF 缩放因子张量」的二元组）、复用已有 `handle` 中的缓存布局（`:937-956`），然后把一长串参数交给 C++ runtime（`:976`）。下面这段代码重点看 `:964-976` 的返回值解包与 `:976` 的调用入口。

```python
# 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/buffers/elastic.py:963-976 节选，省略 :977-996 的 cached 参数与调用期选项
        # Do dispatch
        # 笔记：左侧元组是 C++ runtime 一次返回的全部产物，前四个是接收张量，其余是布局与元数据
        (recv_x, recv_sf,
         recv_topk_idx, recv_topk_weights,
         cloned_topk_idx,
         num_recv_tokens, num_expanded_tokens,
         num_recv_tokens_per_expert_list,
         psum_num_recv_tokens_per_scaleup_rank,
         psum_num_recv_tokens_per_expert,
         num_unaligned_recv_tokens_per_expert,
         recv_src_metadata,
         dst_buffer_slot_idx,
         token_metadata_at_forward,
         channel_linked_list,
         event) = self.runtime.dispatch(x, sf, topk_idx, topk_weights,
                                        cumulative_local_expert_recv_stats,
```

Python 层不改变算法，只是把「本步的张量、上一步的缓存布局、SM/QP 数、事件与同步选项」整理成一次调用；`:977-987` 继续传入 10 个 `cached_*` 参数，`:988-996` 传入 `num_max_tokens_per_rank`、`num_experts`、`num_sms`、`num_qps` 与 `do_cpu_sync` 等，这些字段的来源见 2.6 节的 `EPHandle`。

pybind 把 `runtime.dispatch` 绑定到 C++ 的 `ElasticBuffer::dispatch`（`csrc/elastic/buffer.hpp:1364`）。后者（`buffer.hpp:702` 起）负责校验缓冲区大小（`:962-966`）、清理 Host workspace（`:968-976`，把接收计数清零并以 `std::atomic_thread_fence` 发布），再把 `nccl_context->dev_comm`、`window`、各类布局指针一起传给 `launch_dispatch`（`:980-1003`）。注意这里传的是 2.2 节初始化好的句柄，说明单次调用不再触碰 NCCL 的控制面。

`launch_dispatch`（`csrc/kernels/elastic/dispatch.hpp:141-230`）是 Host 侧启动器，做三件事：按共享内存容量算出 warp 分工（`:170-196`）、填充 `DispatchRuntime::Args`（`:199-226`）、执行 JIT 三步。下面这三行是全章的关键衔接，重点看 `generate` / `build` / `launch` 各自接收什么。

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/elastic/dispatch.hpp:227-229 原文，未省略
    // 笔记：generate 由基类 LaunchRuntime::generate 提供（csrc/jit/launch_runtime.hpp:33-46），内部调用派生类 generate_impl
    const auto code = DispatchRuntime::generate(args);
    // 笔记：build 查缓存、必要时调用 NVCC 生成 CUBIN 并加载（csrc/jit/compiler.hpp:111-160）
    const auto runtime = jit::compiler->build("dispatch", code);
    // 笔记：launch 由 LaunchRuntime::launch 构造启动配置后调用派生类 launch_impl（launch_runtime.hpp:49-71）
    DispatchRuntime::launch(runtime, args, stream);
```

运行期才知道的参数先被拼成源码，再交给编译器生成可加载内核，最后才启动；这三步分别落在 `csrc/jit/launch_runtime.hpp`、`csrc/jit/compiler.hpp` 与 `dispatch.hpp:91-127`。

V2 的内核是**运行期 JIT 编译**的（`README.md:13`），包级初始化 `deep_ep/__init__.py:71-84` 的 `init_jit` 会把 CUDA/NCCL 根路径传给 C++ 编译器对象。`generate` 并非凭空生成算法，而是把运行期才知道的模板参数拼成一段仅用于实例化的源码（`dispatch.hpp:51-89` 的 `generate_impl`）。下面这段代码要重点看三处：`R"(` 原始字符串、`{}` 与 `{{}}` 的区别、以及 `reinterpret_cast<void*>(&{})` 取地址。

{% raw %}
```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 csrc/kernels/elastic/dispatch.hpp:80-88 原文，未省略
return fmt::format(R"(
#include <deep_ep/impls/{}.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{});
}}
)", header_name, func_name);
```
{% endraw %}

这段源码没有任何算法语句，唯一作用是让 NVCC 实例化 `func_name` 指定的模板特化，并通过取地址迫使编译器在 CUBIN 中保留该 kernel 符号（加载器随后用 `cuobjdump -symbols` 提取唯一符号）。

其中 `header_name` 按 `num_scaleout_ranks == 1` 在 `dispatch`（direct 模式）与 `hybrid_dispatch`（hybrid 模式）之间切换；`func_name` 则将运行期才知道的 15–16 个配置参数（是否 NVLink、是否 CPU 同步、是否复用槽位、SM/warp 数、域大小、token 布局、专家数、top-k、QP 数与超时周期等）全部固化为编译期模板实参。

`generate`、`build` 与 `launch` 三步分别落在 `csrc/jit/launch_runtime.hpp`、`csrc/jit/compiler.hpp` 与 `csrc/kernels/elastic/dispatch.hpp`：`generate` 生成实例化源码并附加头文件哈希；`build` 计算缓存键，命中磁盘或内存缓存直接复用，未命中时调用 `nvcc -cubin` 编译、原子重命名写入缓存并加载模块；`launch` 配置共享内存、cooperative/PDL 等属性后提交内核启动。

这种 JIT 机制既避免了安装期组合爆炸，又让内核里的循环边界、warp 分工和 `if constexpr` 分支（例如纯 NVLink 模式下直接裁掉 RDMA 代码、缓存模式下裁掉原子槽位分配）在编译期就完全定型，零运行时分支开销。至此调用期的 Host 侧工作结束，下一节进入 GPU 内核内部，拆解 `dispatch_impl` 如何把路由计算与数据搬运放进同一执行流。

### 2.4 内核期：`dispatch_impl` 的三个阶段

上一节通过 JIT 将运行期配置固化为模板实参并启动了内核，本节进入 GPU 设备侧，回答一个最核心的架构问题：面对逐 token 变化且各 rank 不均衡的路由表，内核如何在**不依赖 Host 预先排布、也不让发送端串行等待全局统计**的前提下，完成动态布局计算与高吞吐搬运？读完本节应能把握三个要点：接收缓冲区的分段设计、两类 warp 的并发分工，以及「主内核 + 收尾内核」的两阶段落位流水线。

核心入口是 `dispatch_impl`（`deep_ep/include/deep_ep/impls/dispatch.cuh`），与之配对的是负责输出整理的 `dispatch_copy_epilogue_impl`（`deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.cuh`）。理解整个内核的关键，在于看清它为什么能把「算全局布局」和「发 token 数据」解耦并行：

```
发送端 GPU（dispatch_impl 内核内两类 warp 并发执行）              接收端 GPU
+--------------------------------------------------+         +------------------------------------+
| [控制面] notify warps（每 block 前 4 个 warp）     |         | 对称内存接收缓冲区（按源 rank 分段）  |
|  1. 统计发往各 rank(去重) 与各 expert 的 token 数  |         | +--------------------------------+ |
|  2. 全 SM 归约 → SM 0 通过 GIN 与对端交换计数      |         | | Rank 0 专属段 (定长槽位 0..M-1) | |
|  3. 算前缀和 psum（供 epilogue 确定输出张量偏移）   |         | | Rank 1 专属段 (定长槽位 0..M-1) | |
+--------------------------------------------------+         | | ...                            | |
                       (互不阻塞)                             | | Rank R-1 专属段                | |
+--------------------------------------------------+         | +---------------+----------------+ |
| [数据面] dispatch warps（其余全部 warp）           |         +-----------------|------------------+
|  1. TMA 异步加载 token (hidden/SF) 到共享内存      |                           |
|  2. 对目标 rank 原子递增取唯一槽位 slot（无需 psum） |                           v (主内核末尾 barrier + PDL 触发)
|  3. get_sym_ptr 选路：                             |         +------------------------------------+
|     - 同 NVLink 域 → TMA store 直写对端窗口        | ======> | dispatch_copy_epilogue_impl        |
|     - 跨节点       → 落本地 send buf → gin.put     |         | 按 psum 前缀和将各段散落 token 整理   |
+--------------------------------------------------+         | 为紧凑或按 expert 展开的用户输出张量   |
                                                             +------------------------------------+
```

上图揭示了 DeepEP dispatch 设计的精髓：**两阶段落位**。如果接收缓冲区是一个全局紧凑数组，发送方必须先等所有 rank 汇总完计数、算出前缀和，才能知道自己该往哪个地址写，通信和统计就会串行等待。DeepEP 的解法是在接收端按**源 rank** 预先切出定长分段（`layout::BufferLayout`，定义于 `deep_ep/include/deep_ep/common/layout.cuh`）：每段预留 `num_max_tokens_per_rank` 个等长槽位（slot），单个槽位内打包存放 hidden、FP8 缩放因子（SF）、top-k 索引/权重以及源 token 元数据。由于每个源 rank 发送的 token 数绝不会超过 `num_max_tokens_per_rank`，发送方只需为每个目标 rank 维护一个本地原子计数器，发送前用 `atomicAdd` 领取一个不重复的段内槽位号，就能立即算出目标接收地址并开始发送，完全不必等待全局前缀和。

基于这套缓冲区布局，`dispatch_impl` 内部划分为三个逻辑阶段与收尾同步。下表汇总各阶段的职责、参与 warp 与产物，其中控制面（第 1、2 阶段）与数据面（第 3 阶段）在内核内并发执行：

| 阶段 | 参与的 warp | 核心职责 | 主要产物 |
|------|------------|---------|---------|
| 1. 计数与通知 | `notify warps`（每 block 前 4 个） | 统计各 expert 与去重后的 rank 发送量，全 SM 归约后由 SM 0 与对端交换 | 各 rank 与本地各 expert 的接收计数 |
| 2. 前缀和定位 | SM 0 的 warp 0 / 1 | 对接收计数做对齐与前缀和，必要时写回 mapped host workspace | `psum_num_recv_tokens_per_*` |
| 3. 逐 token 搬运 | `dispatch warps`（其余 warp） | TMA 装入共享内存、原子申请槽位、按可达性分流发送 | 写入对端接收缓冲区对应槽位的 token |
| 收尾与交接 | 全体 | `gpu_barrier` 保证跨卡数据到达，通过 PDL 触发 copy epilogue | 整理完成的用户输出张量与元数据 |

下面按三个逻辑阶段概括关键设计点：

**第 1 阶段：动态计数与控制面交换。** 每个 block 划分出少量 `notify warps` 专司统计与同步（相比 V1 占用整颗 SM 做 notify，V2 将控制面压缩到 warp 粒度，把更多 SM 留给搬运）。它们并行扫描 `topk_idx`，在共享内存中累加发往每个 expert 与每个 rank 的数量——需要注意，同一个 token 的多个 top-k 专家可能落在同一个目标 rank 上，因此 expert 计数直接累加，而 rank 计数必须先在 warp 内对目标 rank 去重，否则同一份 token 会向同一 rank 重复发送并多占槽位。所有 SM 将本地计数归约到 workspace 后，由 SM 0 通过 `NCCLGin` 将计数发给对端（rank 计数与 NVLink 域内 expert 计数走 `put_value` 轻量写，跨机 expert 计数走 `gin.put` 批量写），同时等待并收集对端发来的计数。随后 SM 0 将每个本地专家的接收数量向上对齐到 `kExpertAlignment`（便于后续分组 GEMM 访存对齐）；若启用了 `kDoCPUSync`，还会把计数写入 mapped host workspace 供 CPU 侧获知实际接收大小。

**第 2 阶段：前缀和定位。** SM 0 的两个 warp 分别在 warp 内对 rank 接收量做包含式前缀和（最后一项即总接收 token 数，写入 `psum_num_recv_tokens_per_scaleup_rank`）、对对齐后的 expert 接收量做排他式前缀和（标记每个专家输出段的起始偏移，写入 `psum_num_recv_tokens_per_expert`）。这两份前缀和在内核末尾与接收缓冲区一并交给后续的 copy epilogue，用于从分散的源 rank 分段中定位有效数据。

**第 3 阶段：逐 token 搬运与路径分流。** 与控制面并行的 `dispatch warps` 负责实际搬运，每个 warp 视作一个独立通道，初始化各自的 `NCCLGin` 句柄后循环处理分配给自己的 token：

1. **异步装载与打包**：用 TMA（`tma_load_1d` + mbarrier）将 token 的 hidden 向量异步载入共享内存（FP8 的 SF 走 `cp.async`），同时读取 top-k 索引与权重，并把「源 rank 与源 token 编号」写入槽位元数据区，供后续 combine 反向寻址。
2. **槽位分配与缓存复用**：对当前 token 的目标 rank 去重后，对目标 rank 对应的本地发送计数器执行 `atomicAdd` 取得段内槽位号，并将「源 rank 段偏移 + 段内槽位」编码记录到 `dst_buffer_slot_idx`。若本次调用传入了缓存的 `EPHandle`（编译期模板参数 `kReuseSlotIndices == true`），则直接读取上次记录的槽位号，跳过原子分配，同时保证两轮写入位置完全确定。
3. **拓扑选路发送**：根据 `gin.get_sym_ptr` 判断目标 rank 是否处于同一 NVLink 可达域，决定走内存语义直写还是消息语义 RDMA。以下保留 `deep_ep/include/deep_ep/impls/dispatch.cuh:371-393` 的核心分流骨架，它直接对应引言中划分的两类通信语义：

```cpp
// 中文注释为笔记所加（以「笔记：」开头）；以下为 deep_ep/include/deep_ep/impls/dispatch.cuh:371-393 原文
            // Issue TMA NVLink stores
            EP_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k selection");
            // 笔记：同 NVLink 域内返回映射后的对端窗口指针，跨节点返回 nullptr
            const auto dst_ptr = stored_dst_slot_idx >= 0 ?
                gin.get_sym_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
                nullptr;
            if (dst_ptr != nullptr)
                // 笔记：内存语义路径——直接通过 TMA 异步写入对端显存窗口
                ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
            ptx::tma_store_commit();
            __syncwarp();

            // Issue RDMA put
            // 笔记：编译期分支，纯 NVLink 场景下整个 RDMA 路径会被裁掉
            if constexpr (not kIsScaleupNVLink) {
                ptx::tma_store_wait<1>();
                __syncwarp();

                if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
                    // 笔记：消息语义路径——数据已先落入本地 send_buffer，由 GIN put 经网卡发往对端窗口
                    gin.put<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                                    send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
                }
                __syncwarp();
            }
```

主内核最后执行一次全体 `comm::gpu_barrier`，确保所有 NVLink 直写与 RDMA 写入均已在对端落定，随后调用 `cudaTriggerProgrammaticLaunchCompletion()`（PDL，Programmatic Dependent Launch）提前触发后续的 `dispatch_copy_epilogue_impl`，并清零本轮发送计数器。

**收尾整理与跨机 hybrid 扩展。** `dispatch_copy_epilogue_impl` 在 `cudaGridDependencySynchronize()` 处等待主内核数据可见后，依据 `psum` 前缀和遍历各源 rank 分段的有效槽位，将数据紧凑写出为接收张量（在展开模式 `kDoExpand` 下，还会按专家前缀和将同一 token 展开拷贝到其命中的每个本地专家段中，并把展开后的位置写回 `recv_src_metadata` 供 combine 回收）。对于跨机多节点场景，DeepEP 使用对称结构的 `hybrid_dispatch_impl`（`deep_ep/include/deep_ep/impls/hybrid_dispatch.cuh`）：它将数据面进一步拆为 `scaleout warps` 与 `forward warps`，token 先沿同 rail 跨机发往目标节点的代理 rank（每个目标节点只传一次，避免同一 token 经跨机链路重复发送给同节点的多张卡），再由目标节点内的 `forward warps` 经高速 NVLink 转发至最终 GPU。

至此，`dispatch` 如何将动态计数、槽位分配、路径分流与输出整理串成流水线已经清晰。代码中反复出现的 `NCCLGin` 究竟如何判定可达性、管理 QP 共享并完成全 GPU 同步？下一节展开这层设备侧封装。

### 2.5 设备侧 GIN 封装：Team 判定与两条数据路径

上一节在搬运路径中调用了 `NCCLGin::get_sym_ptr`、`put`、`put_value` 与 `comm::gpu_barrier`。本节聚焦这层薄而关键的设备侧封装（`deep_ep/include/deep_ep/common/handle.cuh` 与 `common/comm.cuh`），回答三个核心问题：NCCL 的三类 Team 如何映射物理拓扑并缩减跨机连接数？`NCCLGin` 如何对外屏蔽 LSA 内存语义与 GIN 消息语义的差异？以及多个 warp 如何共享有限的 QP 并在无 CPU 介入的情况下完成全局 barrier？

**1. 三类 Team 视图与 Rail-Optimized 拓扑映射**

NCCL 在 `ncclDevComm_t` 中预定义了三个通信子集（Team），分别对应三种物理范围：

- **World Team**：通信组内的全体 rank。
- **LSA Team**：同一 P2P / NVLink 可达域内的 rank 集合（通常对应单台节点内的多张 GPU）。
- **Rail Team**：从每个 LSA 域中取出相同 local rank 编号组成的跨节点集合，与 LSA Team 逻辑正交，stride 等于 LSA 域大小。

以「2 个节点 × 每节点 8 卡」为例：LSA 域是 `{0..7}` 与 `{8..15}`，而 Rail 0 是 `{0, 8}`、Rail 1 是 `{1, 9}`，依此类推。这正对应大规模智算集群常见的 **Rail-Optimized** 组网——每个节点的第 `i` 号 GPU 连接同一平面的 Leaf 交换机，同号 GPU 跨节点通信只需单跳 Leaf，避免穿越顶层 Spine。正因如此，DeepEP 在 hybrid 模式下将 GIN 连接类型设为 `RAIL`（见 2.2 节），跨机建链数从「对每个远端 GPU 各建一条」缩减为「对每个远端节点仅建一条」，大幅降低了大规模 EP 集群的 QP 与内存开销。

**2. `NCCLGin`：统一寻址基准与双路径自动分流**

`NCCLGin` 在内核线程构造时缓存三类 Team、底层 `ncclGin` 句柄以及本 rank 的窗口映射基址 `lsa_base_ptr`（`handle.cuh`）。它本身不实现网络协议，而是为上层内核提供一套「优先走内存语义，不可达时自动回退到 GIN 消息语义」的统一接口：

- **可达性判定与 LSA 指针换算**：`is_nvlink_accessible` 按模板传入的 Team 类型做编译期/轻量区间判定（LSA Team 恒为可达；World Team 判断目标是否落在本节点区间内；Rail Team 仅自身可达）。当目标可达时，`get_sym_ptr` 利用相对 `lsa_base_ptr` 的偏移调用 `ncclGetLsaPointer` 算出对端窗口在**本进程虚拟地址空间**中的映射指针。此后 GPU 发起的 TMA store 或原子指令，由硬件地址转换与 NVLink 控制器直接完成对端显存读写，全程不经过网卡、WQE 或 doorbell。
- **GIN 消息路径回退**：当目标跨节点（`get_sym_ptr` 返回 `nullptr`）时，调用统一转为 `ncclGin` 的消息语义接口，参数不再是裸指针，而是「窗口句柄 + 相对 `lsa_base_ptr` 的字节偏移 + 目标 rank」。

下表汇总 `NCCLGin` 核心封装方法在两种路径下的底层映射：

| 封装方法 | 面向场景 | 同 NVLink 域（内存语义） | 跨节点（GIN 消息语义） |
|---------|---------|------------------------|----------------------|
| `get_sym_ptr` | 地址查询与选路 | 返回对端 LSA 窗口指针 | 返回 `nullptr`，触发上层走 RDMA |
| `put` / `get` | 大块数据搬运（token、Engram 表） | 上层直接用 TMA 读写，不调用此项 | `ncclGin::put` / `get`（窗口 + 偏移） |
| `put_value` | 轻量标量同步（notify 计数） | `ptx::st_relaxed_sys` 直接写对端 | `ncclGin::putValue` 经网卡写入 |
| `red_add_rel` | 跨卡原子累加信号 | `ptx::red_add_rel_gpu/sys` | `ncclGin::signal` 远端信号累加 |
| `flush` / `signal` / `wait` | 同步与在途刷空 | — | 直接映射 `ncclGin` 同名方法 |

**3. QP 池解耦共享与无 CPU 参与的 `gpu_barrier`**

为了同时支撑大量并发 warp 与受限的硬件网卡 QP 配额，DeepEP 通过 `comm::get_qp_mode`（`deep_ep/include/deep_ep/common/comm.cuh`）将 warp 通道与 QP 解耦：

- **控制面隔离**：`notify warp` 固定独占或使用 QP 0，避免控制面计数与数据面大包争抢队列。
- **数据面按比例弹性分配**：若当前启动的 SM 数不超过剩余可用 QP 数，则每颗 SM 独享若干 QP（采用 CTA 级共享，减少跨 SM 锁竞争）；若 SM 数大于可用 QP 数，则所有 SM 轮询共享整个可用 QP 池（采用 GPU 级共享）。

内核前后的跨卡同步同样完全在设备侧完成，不依赖 CPU 介入。`comm::gpu_barrier`（`comm.cuh`）根据通信域组合执行四步操作：

1. **刷空在途传输**：先提交并等待本地在途 TMA store 完成，再由各 warp 并行 `flush` 全部活跃 QP；若处于混合 NVLink 与 RDMA 的 World 域，额外执行一次系统级内存屏障（`fence_acq_rel_sys`），确保此前 NVLink 写操作对所有设备可见。
2. **跨 SM 汇合**：通过 cooperative grid sync 确保本卡所有 SM 均已完成发送与刷空。
3. **跨卡发信号与轮询**：NVLink 域内通过向各 peer 信号位执行系统级原子加并按相位轮询完成同步；跨节点 GIN 域则由 SM 0 向各 peer 发送 `ncclGin_SignalInc` 信号，随后以 `acquire` 语义轮询本地信号表直至达到期望计数（带超时防挂死检查，见 3.4 节）。在同时存在 scaleup 与 scaleout 的 hybrid 模式下，SM 0 负责 scaleup barrier，其余 SM 并行执行 scaleout barrier，进一步压缩同步耗时。
4. **退出前二次汇合**：确保所有 SM 在确认全网数据就绪后再进入下一阶段。

至此，设备侧的选路、QP 调度与跨卡同步机制已全部厘清。dispatch 顺利把 token 送达目标专家并留下了布局元数据，下一步专家计算完成后，如何把结果准确送回源 rank 并做归约？下一节拆解 combine 与 `EPHandle`。

### 2.6 combine 与 `EPHandle`：布局信息如何跨两次调用传递

前两节完成了「token 从源 rank 发散到目标专家」的 dispatch 路径。专家 GEMM 计算完成后，必须执行逆向的 combine：把分散在各卡上的专家输出按原始路由送回各自源 rank，并按 top-k 权重（以及可选 bias）汇总归约。如果让 combine 重新扫描路由表并推导布局，不仅产生重复开销，而且原子分配的非确定性也会导致两次映射对不上。本节回答两个核心问题：`EPHandle` 如何将 dispatch 的动态布局固化并传递给 combine？combine 内核又如何在单机与跨机场景下压缩回传带宽？

**1. `EPHandle`：与通信资源解耦的布局快照**

`EPHandle`（定义于 `deep_ep/buffers/elastic.py`）由 `dispatch` 构造并返回，随后作为必填参数传给 `combine`。它在设计上有一个清晰的边界：**只保存单次路由产生的布局与元数据快照，不持有任何通信资源句柄**（`dev_comm` 与 `window` 始终归属 `ElasticBuffer` 复用），因此可以安全地在多次调用间传递甚至缓存。下表列出 `EPHandle` 的核心字段及其在 combine 中的作用：

| 核心字段 | 含义 | 在 combine / 缓存 dispatch 中的作用 |
|---------|------|-----------------------------------|
| `topk_idx` | dispatch 时的 top-k 专家路由副本 | 确定回传目标 rank 与接收端归约掩码 |
| `recv_src_metadata` | 每条接收 token 对应的「源 token 全局编号、源 rank/槽位及展开后位置」 | combine 反向寻址的核心映射表 |
| `psum_num_recv_tokens_per_scaleup_rank` | 各源 rank 接收量的前缀和（末项为总接收 token 数） | 在无 CPU 同步模式下，供 combine 直接从 GPU 读取实际 token 数 |
| `dst_buffer_slot_idx` | dispatch 分配的目标槽位编码 | 作为缓存 handle 传回下一次 dispatch 时直接复用槽位，跳过原子分配 |
| `num_sms` | dispatch 使用的 SM 数 | combine 默认沿用相同 SM 配置 |
| `token_metadata_at_forward` / `channel_linked_list` | hybrid 模式记录的跨机转发链表 | 供 `hybrid_combine` 按原转发通道逆向汇聚 |

**2. combine 的两阶段对称结构与局部预归约**

与 dispatch 的「主内核 + copy epilogue」对称，combine 在设备侧同样拆为两步，并通过 PDL 衔接：

- **主内核 `combine_impl`（`deep_ep/include/deep_ep/impls/combine.cuh`）**：各 warp 均分本卡的接收 token，从 `recv_src_metadata` 中还原出该 token 的源 rank 与源位置。这里包含一项关键的流量优化：在展开布局（每个命中的本地专家各持有一份输出）且允许提前归约（`kAllowMultipleReduction`）时，如果同一个 token 在**本 rank 命中了多个本地专家**，warp 会先在共享内存中将这几份本地专家输出**局部预归约成一份向量**再发回源 rank，直接省去重复传输；若不允许提前归约（例如需要逐专家保留未归约输出），则按展开模式逐路回传。发送路径依然复用 `NCCLGin::is_nvlink_accessible` 分流——同 NVLink 域直接 TMA 写入源 rank 接收缓冲区，跨节点则先落本地 send buffer 再调 `gin.put` 经 RDMA 回传。
- **收尾内核 `combine_reduce_epilogue_impl`（`deep_ep/include/deep_ep/impls/combine_reduce_epilogue.cuh`）**：在主内核末尾 `gpu_barrier` 确认所有回传片段到达后，由 PDL 触发执行。它按 `topk_idx` 从接收缓冲区的对应段中收集同一 token 来自不同 rank（或不同 top-k）的片段，执行最终向量累加归约，同时支持融合叠加两个可选残差项（`bias_0` / `bias_1`），并将归约结果与 top-k 权重写回输出张量。

在跨机多节点的 **hybrid 模式（`deep_ep/include/deep_ep/impls/hybrid_combine.cuh`）** 中，这种“先局部归约、再跨机传输”的思想进一步延伸到了节点边界：内核将 warp 分为 `scaleup warps` 与 `forward warps`，先借助 dispatch 留下的 `channel_linked_list` 在节点内通过高带宽 NVLink 将各卡专家输出汇聚到对应 rail 槽位并做预归约，再由 `forward warps` 沿 rail 跨机发回源节点。这样每个 token 在低带宽的跨机 RDMA 链路上最多只需传输一次，显著降低跨机流量。

**3. 缓存 handle 复用（`cached_mode`）**

将第一次 dispatch 返回的 `EPHandle` 作为 `handle=` 参数再次传给下一次 `dispatch` 时，`ElasticBuffer` 会自动进入缓存模式：直接复用 `handle` 中的 `topk_idx`、前缀和与 `dst_buffer_slot_idx`，强制关闭 `do_cpu_sync`，并在内核侧触发编译期分支 `kReuseSlotIndices`——跳过原子槽位分配与重复布局统计，直接把新数据写到上一轮固定的槽位中。对于推理 decode 阶段或配合确定性排序（`EPHandle.deterministic_sort`）回放固定路由的场景，这一机制能够彻底消除每轮的布局计算与 CPU 同步开销。

至此，dispatch 与 combine 的完整调用链已经闭环。接下来回到 2.2 节第 3 步留下的设计问题：底层承载所有对称通信窗口的 `symmetric::alloc`，为什么需要三种不同的内存实现？

### 2.7 对称内存的三种实现

2.2 节初始化期提到，`NCCLSymmetricMemoryContext` 会调用 `symmetric::alloc` 申请对称内存，再将其整体注册为 `ncclWindow_t`。本节回扣这一伏笔（以及 2.1 节中「启用 CPU 段时强制新建 communicator」的规则），说明为什么单一的显存分配不够用、三种实现各自解决什么问题，以及它们向 NCCL 交付的统一契约。

核心入口在 `csrc/kernels/backend/symmetric.hpp` 的 `symmetric::alloc`，它根据是否配置了 CPU 弹性内存段（`num_cpu_bytes > 0`）以及是否开启 hybrid 模式，在三种实现间自动选择：

| 实现类 | 虚拟地址空间布局（连续且 2 MB 对齐） | 适用场景 |
|-------|-----------------------------------|---------|
| `GPUSymmetricMemory` | 纯 GPU 显存（封装 `ncclMemAlloc`） | 默认路径，全部通信缓冲区驻留 HBM |
| `ElasticSymmetricMemory` | `[GPU 显存段] + [本卡 NUMA 本地 CPU 内存段]` | 显存容量受限或需要挂载只读大表（如 Engram）时的弹性扩容 |
| `HybridElasticSymmetricMemory` | `[GPU 显存段] + [同节点 rank 0..N-1 各自的 CPU 段]` | hybrid 模式下，让同节点各卡均可经统一窗口访问节点内所有 CPU 内存段 |

理解这三种实现需要把握三个关键设计点：

1. **CPU 段的定位是容量扩容，而非热路径传输**：GPU 与网卡同样可以通过注册后的虚拟地址对 NUMA 本地主存发起 DMA 读写，这并不改变「由 GPU 内核发起通信」的执行模型；但由于主机内存带宽远低于 HBM，CPU 段主要用于承载显存放不下的大缓冲区、显存不均衡的 EP 场景或 1.3 节提到的 Engram 只读查找表，而不承载对延迟敏感的热路径 token。
2. **用 CUDA 虚拟内存管理拼接异构物理页**：后两种实现利用 CUDA Driver API 的虚拟内存管理机制（保留一段连续虚拟地址空间 → 分别创建 GPU 显存与 CPU 内存物理句柄并映射至同一 VA 区间 → 开启 GPUDirect RDMA 访问属性），把物理上分离的显存与内存封装成一块对 NCCL 透明的连续地址块。在 `HybridElasticSymmetricMemory` 中，同节点各进程还会将各自 CPU 段导出为 POSIX 文件描述符（`(pid, fd)`），经 Python `all_gather_object` 交换后借助 Linux `pidfd_getfd` 与 `cuMemImportFromShareableHandle` 导入并顺序映射到同一段连续 VA 尾部。
3. **面向 NCCL 的统一契约与隔离策略**：三种实现共同保证产出「连续且 2 MB 对齐」的虚拟地址区间，供 `ncclCommWindowRegister` 一次性注册。需要明确的是，各 rank 本地保留的虚拟基址并不需要彼此相等，跨卡的统一对称 VA 视图是由 NCCL 在窗口注册阶段建立、并由 `ncclGetLsaDevicePointer` / `ncclGetLsaPointer` 按 peer 换算完成的。此外，一旦启用了 CPU 弹性段，DeepEP 会设置 `NCCL_ELASTIC_BUFFER_REGISTER`（必要时调整 `NCCL_WIN_STRIDE`）以告知 NCCL 适配超出单卡显存的窗口注册，同时在 2.1 节中传入 `force_new_comm=True` 强制新建独立 communicator，避免与 PyTorch 默认通信器产生状态干扰。

到这里，V2 基于 NCCL 对称内存与 GIN 的完整架构已全部拆解完毕。作为第二章的收尾，下一节回头对照 V1 的 NVSHMEM 后端，总结两代架构演进的本质区别。

### 2.8 两代后端：从 NVSHMEM 到 NCCL Gin

前面七节完整追踪了 V2 的主路径。本节回扣 1.4 节与 1.5 节的对比，简明梳理 V1（`deep_ep/buffers/legacy.py`、`csrc/legacy/buffer.hpp`、`csrc/kernels/backend/nvshmem.cu`）的底层资源架构，从而更清晰地看到 V2 切换至 NCCL Gin 后在系统复杂度与能力边界上的真实变化。

V1 全程不持有 `ncclComm_t`，而是采用「机内与跨机完全割裂」的双轨资源体系：

- **机内路径（CUDA IPC）**：在 `Buffer.__init__` 期间，各 rank 通过 `torch.distributed` 交换设备 ID 与内存句柄，C++ 侧通过 `cudaIpcOpenMemHandle`（在多节点 NVLink 域 `allow_mnnvl` 下则使用 `CUmemFabricHandle`）把同域对端显存直接映射到本地，用于机内 P2P 搬运。
- **跨机路径（NVSHMEM + IBGDA）**：Python 侧在初始化前通过进程级环境变量（启用 `NVSHMEM_IB_ENABLE_IBGDA=1`、配置每 PE 的 RC QP 数量、队列深度与 team 上限等）驱动 `nvshmem::init` 建立独立的 PE 通信域与对称堆，并在低延迟模式下按机内卡数步长切分跨节点子 team；内核中则直接引入 NVSHMEM 的 `non_abi` 内部头文件手写 WQE 与网卡门铃操作（见 1.5 节）。

V2 彻底移除了 `ElasticBuffer` 路径上对 NVSHMEM 与 CUDA IPC 的独立管理，将机内、跨机与控制面全部收敛到 NCCL 之上。下表总结两代后端的架构变化：

| 维度 | V1（`Buffer`） | V2（`ElasticBuffer`） |
|------|---------------|----------------------|
| 机内（NVLink 域） | CUDA IPC / `CUmemFabricHandle` 共享内存 | NCCL 对称内存窗口 + LSA 指针 + TMA store |
| 跨机（RDMA） | NVSHMEM 对称堆 + IBGDA（仓库内维护设备侧驱动逻辑） | NCCL 对称内存窗口 + GIN 设备 API（`gin.put` / `get`） |
| 进程间控制面 | 独立交换 IPC handles 与 NVSHMEM unique ID | 默认复用 PyTorch 已有 NCCL communicator |
| 资源配置与运维 | 环境变量隐式配置，需单独部署 NVSHMEM / GDRCopy | 结构体声明式申请 `ncclDevComm`，仅依赖 NCCL 2.30.4+ |
| 能力边界取舍 | 支持零 SM 占用的纯 RDMA 低延迟接收 hook | 扩展上限提升至 EP2048，但不再提供零 SM 占用的 RDMA 低延迟 EP |

从架构视角看，V2 的核心收益是**消除了重复的基础设施层**：不再为了 MoE 通信单独维护第二套通信域、第二套内存抽象与易碎的底层网卡门铃代码，而是把这些通用能力下沉给 NCCL，让 DeepEP 自身更纯粹地聚焦于 MoE 路由布局与内核调度。代价则是 V1 中面向推理 decode 的零 SM 占用纯 RDMA 低延迟路径并未在 V2 中等价保留。

至此第二章的全链路拆解闭合：初始化期一次性准备好 communicator、设备上下文、对称内存与窗口；调用期经由 Python 参数整理、C++ 启动器与 JIT 编译进入 GPU 内核，在单一执行流内完成动态计数、双路径分流、反向归约与无 CPU 同步。第三章跳出调用链细节，从系统设计视角提炼 DeepEP 性能优势的来源、各场景取舍以及后续精读源码的路线。

---

## 三、设计要点与源码阅读路径

第二章沿着「初始化 → 调用 → 内核 → 封装 → 后端」走完了完整的代码骨架。本章不再追踪具体调用，而是站在架构设计的高度回答三个问题：DeepEP 在 MoE 通信中究竟省掉了哪些开销？它的核心抽象（定制内核、多粒度重叠、低延迟取舍与工程保障）是如何相互配合的？如果要带着这套框架自己深入仓库源码，应该按什么顺序阅读？

### 3.0 性能来源总账：DeepEP 在 MoE 通信里省掉了什么

DeepEP 的高吞吐与低延迟并非来自某一项孤立的底层技巧，而是源于一条贯穿全栈的设计原则：**尽可能把布局计算、地址分配、路径选择与数据搬运保留在同一条 GPU 执行流内，消除一切不必要的 Host 往返、全局串行等待与跨机重复流量**。下表将第二章拆解出的各项核心机制汇总成一张性能来源总账，列出每一项所消除的开销与对应源码位置：

| 核心机制 | 消除的传统开销 | 关键源码位置 |
|---------|--------------|------------|
| 内核内现算布局（notify warps + 前缀和） | Host 侧统计收发量及每步必须的 CPU-GPU 同步 | `impls/dispatch.cuh` |
| 按源 rank 分段 + 本地原子取槽 | 发送端必须等待全局前缀和算完才能发数据的串行依赖 | `impls/dispatch.cuh`、`common/layout.cuh` |
| 同一内核按拓扑自动分流（LSA vs GIN） | 机内流量绕道网卡，或跨机与机内流量争抢同一路径 | `impls/dispatch.cuh`、`common/handle.cuh` |
| 主内核 + PDL + epilogue 两阶段落位 | 两次内核间的串行排空等待，以及按最大容量搬运空槽位的浪费 | `impls/dispatch.cuh`、`impls/dispatch_copy_epilogue.cuh` |
| 局部预归约与 hybrid 跨机两级转发/归约 | 同一 token 在跨机 RDMA 链路上向同节点多卡重复传输 | `impls/hybrid_dispatch.cuh`、`impls/combine.cuh`、`impls/hybrid_combine.cuh` |
| `EPHandle` 缓存复用（`cached_mode`） | 固定路由或 decode 场景下每轮重复的原子分配、布局统计与 CPU 同步 | `buffers/elastic.py`、`impls/dispatch.cuh` |

需要特别指出的是，上述机制彼此协同依赖，单看其中任意一项都无法发挥全部效果。例如，单纯把 token 路由统计搬到 GPU 上（notify warps）并不足以提速——如果发送端仍要等待统计汇总后才能获取目标地址，通信就会被阻塞在统计之后；正是因为接收缓冲区按源 rank 预留了定长分段，dispatch warps 才能通过本地原子取槽直接拿到最终写入地址，从而与 notify warps 并发执行，让「路由解析 → 取槽 → TMA / GIN 发送」在无中间表落地的条件下一次走通。下面四节分别拆解这几条核心设计主线。

### 3.1 面向不规则 all-to-all 的定制内核

总账中最底层的一项决策，是放弃复用 `ncclAlltoAll` 这类等量规整集合操作，转而编写面向 MoE 动态路由的定制内核。这一决策在代码架构上沉淀为三项关键抽象：

1. **布局计算内联化**：由每个 block 内少量的 `notify warps` 在共享内存中完成逐 token 统计与同 rank 去重，通过 GIN 交换计数并产出前缀和（V2 体现为 `psum_num_recv_tokens_per_*`，V1 体现为 `rank_prefix_matrix` / `channel_prefix_matrix`），彻底消除 Host 侧预排表。
2. **Warp 级通道化并行**：相比 V1 以整颗 SM/block 绑定通信通道，V2 将调度粒度细化到 warp（每个 dispatch warp 作为独立通道并按 `get_qp_mode` 共享 QP 池），既允许控制面 notify 与数据面搬运在同一 SM 内并行，也让通道数与 SM/QP 数量彻底解耦。
3. **数据与布局解耦**：接收缓冲区采用定长分段槽位承载原始数据，源 token 映射单独记入 `recv_src_metadata` 并封装进 `EPHandle`，使得主搬运逻辑不必关心最终按 expert 展开或归约的张量形态，同时也为 combine 反向寻址与缓存复用打下基础。

正是因为通信逻辑直接进入 GPU 内核且粒度细化到 warp，DeepEP 才得以突破传统集合通信的粗粒度边界，实现多层次的计算-通信重叠。

### 3.2 内核级通信带来的重叠

传统集合通信通常以独立内核或独立流任务的形式存在，计算与通信往往只能在整层算子之间做粗粒度重叠。DeepEP 借助设备侧 GIN 与 CUDA 硬件特性，将重叠能力扩展到了三个逐级放大的层次：

1. **Warp / Token 级微流水线重叠**：在单个 dispatch/combine 内核内部，由于 `gin.put` 由 GPU 线程直接发起且异步执行，省去了「内核结束 → Host 代理线程提交 → 网卡发送」的往返延迟；每个 warp 在为下一个 token 执行 TMA 共享内存装载的同时，前一个 token 的 TMA store 或 RDMA 写已在后台并行推进，最后由纯 GPU 侧的 `gpu_barrier` 统一确认到达。
2. **内核间 PDL 衔接重叠**：主搬运内核与收尾整理内核（`dispatch_copy_epilogue` / `combine_reduce_epilogue`）之间并非硬性串行排空，而是借助 Hopper/Blackwell 支持的 **PDL（Programmatic Dependent Launch）** 机制——主内核末尾触发完成信号后，收尾内核得以提前启动并完成前期准备，在 `cudaGridDependencySynchronize()` 处等待主内核数据可见即可立即开始整理，压缩内核切换空转时间。
3. **流级异步通信-计算重叠**：面向外部 PyTorch 模型，DeepEP 通过 `async_with_compute_stream` 与返回的 `EventOverlap` 对象（`deep_ep/buffers/elastic.py`）将通信内核与专家计算或注意力计算解耦到不同 CUDA Stream；上层只需在真正消费接收张量之前调用 `event.current_stream_wait()`，即可将网络传输时间隐藏在相邻层的计算之后。

不过，高吞吐训练依赖大 batch 来摊薄开销，而推理 decode 阶段的 batch 极小，通信延迟与 SM 占用会立刻暴露为端到端时延瓶颈。下一节看 DeepEP 如何针对推理低延迟场景做出专门取舍。

### 3.3 面向推理的低延迟设计

在推理 decode 阶段，单步处理的 token 数量极少，网络带宽远未打满，真正决定延迟的是内核启动、多层转发、CPU 同步以及 SM 算力抢占带来的固定开销。V1 为此单独提供了 `low_latency_dispatch` / `low_latency_combine` 接口（`deep_ep/buffers/legacy.py`），集中体现了四项面向极低延迟的工程取舍：

- **纯 RDMA 直达，跳过机内转发**：即使在跨机场景下也让所有 rank 直接经 RDMA/IBGDA 互访，不经过 NVLink 二次中转，牺牲部分吞吐换取最低端到端跳数与延迟。
- **固定缓冲 + 零 CPU 同步（兼容 CUDA Graph）**：按最大可能 token 数预先固定分配接收区，全程不向 CPU 回传接收计数，确保整个 decode 通信链路能够被完整捕获进 CUDA Graph。
- **零 SM 占用的接收 hook**：启用 `return_recv_hook=True` 后，发送内核只管向网卡提交 RDMA 请求并立即退出，不滞留 SM 等待对端到达；调用方先执行其他计算，直到真正需要接收数据时再触发轻量 hook 检查到达，实现通信期间零 SM 占用。
- **通信内联量化与慢节点诊断**：支持通信路径内直接启用 FP8 量化压缩传输体积，并提供 `*_wait_recv_cost_stats` 统计各卡等待耗时，便于在线定位网络抖动或慢节点。

V2 为了简化生态与维护成本，将高吞吐与低延迟接口统一收敛为 `ElasticBuffer`，通过 `async_with_compute_stream`、`do_cpu_sync=False` 与缓存 `EPHandle` 来满足大部分低延迟与异步重叠诉求。但在选型时必须明确一个架构边界：**V2 不再提供 V1 那种零 SM 占用的纯 RDMA 低延迟 EP 路径**（`README.md`）。对 decode 阶段极致尾延迟与零 SM 占用有强诉求的场景，仍需参考 V1 的低延迟内核实现（`csrc/kernels/legacy/internode_ll.cu`）。

除了针对不同场景的路径取舍，仓库中还有几项贯穿全库、提升大规模集群可用性的共性工程设计，下一节做集中归纳。

### 3.4 工程细节

在把算法落地到千卡级生产集群时，有四项相对独立但直接影响稳定性与端到端性能的工程机制贯穿于 V1/V2 之中：

- **布局缓存复用**：通过将首次 dispatch 产出的 `EPHandle` 传回后续调用（`buffers/elastic.py`），内核走 `kReuseSlotIndices` 编译期路径跳过原子取槽、重算布局与 CPU 同步，适合推理 decode 与确定性回放。
- **专家粒度对齐（`expert_alignment`）**：在 notify 归约阶段将每个本地专家的接收 token 数向上对齐到指定倍数（如 16/64/128），使展开后的接收张量天然满足后续分组 GEMM（Grouped GEMM）的硬件分块与访存对齐要求，避免额外拷贝补齐。
- **在线 rank 动态屏蔽**：V1 低延迟路径提供 `low_latency_update_mask_buffer`（`buffers/legacy.py`），允许在不重建整个通信域的前提下动态屏蔽故障 rank，服务于在线推理的快速故障隔离。
- **设备侧超时自检与防挂死**：分布式设备侧内核一旦某张卡掉队极易静默挂死且极难排查。DeepEP 将超时时长（默认 `num_gpu_timeout_secs=100`）经 Host 换算为 GPU 时钟周期数并作为编译期模板参数 `kNumTimeoutCycles` 传入内核；所有关键轮询等待（notify 汇合、计数接收、`gpu_barrier`）均统一经 `comm::timeout_while`（`common/comm.cuh`）包裹，超时后打印 rank、当前状态与期望值等诊断现场，随后触发 `ptx::trap()` 主动中止内核，避免整群任务无日志卡死。

至此，DeepEP 从问题背景、完整调用链到核心设计取舍的全景图已经构建完成。最后一节给出按模块递进的源码阅读路线，方便读者按需回到仓库自行深入细节。

### 3.5 建议的源码阅读路径

带着本文建立的架构框架回到 `DeepEP` 仓库自行探索具体实现时，建议按照第二章的调用链顺序由外向内逐层推进——先走通 V2 主路径，最后再按需对照 V1。下表给出七步推荐阅读顺序与每一步的核心关注点：

| 顺序 | 建议阅读文件 | 核心关注点 |
|------|------------|-----------|
| 1 | `tests/elastic/test_ep.py`、`deep_ep/buffers/elastic.py` | 上层调用范式、`ElasticBuffer` 参数整理与 `EPHandle` 字段定义 |
| 2 | `deep_ep/utils/comm.py`、`csrc/kernels/backend/nccl.cu` | communicator 复用/自建分支、`NCCLSymmetricMemoryContext` 初始化四步 |
| 3 | `csrc/kernels/backend/symmetric.hpp` | `symmetric::alloc` 如何用纯显存或 CUDA 虚拟内存管理构造统一对称窗口 |
| 4 | `csrc/elastic/buffer.hpp`、`csrc/kernels/elastic/dispatch.hpp`、`csrc/jit/compiler.hpp` | Host 启动器如何组装 `Args` 并执行 JIT 的 generate / build / launch |
| 5 | `deep_ep/include/deep_ep/common/handle.cuh`、`comm.cuh`、`layout.cuh` | `NCCLGin` 选路封装、Team 判定、QP 分配、`gpu_barrier` 与缓冲区槽位布局 |
| 6 | `deep_ep/include/deep_ep/impls/dispatch.cuh`、`dispatch_copy_epilogue.cuh`、`combine.cuh`（及 `hybrid_*.cuh`） | 两阶段落位、warp 并发分工、NVLink/RDMA 分流与 hybrid 跨机两级转发/归约 |
| 7 | `deep_ep/buffers/legacy.py`、`csrc/legacy/buffer.hpp`、`csrc/kernels/legacy/internode_ll.cu` | V1 的 CUDA IPC + NVSHMEM 初始化，以及零 SM 占用的低延迟内核实现（对照用） |

如果时间有限，只想快速抓住最核心的通信实现，可以直接聚焦第 2、5、6 步：它们分别对应「NCCL 底层能力接入」「设备侧抽象封装」与「MoE 定制内核主体」。

---

## 参考资料

- DeepEP 官方源码仓库：[github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)（本笔记基于 v2.1.0）
- DeepEP V1 legacy 文档：官方仓库 `docs/legacy.md`（NVSHMEM 时代的接口、性能数据与示例）
- NCCL 官方源码仓库：[github.com/NVIDIA/nccl](https://github.com/NVIDIA/nccl)（本笔记对照 master 分支；device API 声明见 `src/nccl.h.in`、`src/include/nccl_device/core.h`、`src/include/nccl_device/gin.h`）
- NCCL 设备 API 用户文档：`docs/userguide/source/usage/deviceapi.rst`（GIN、LSA、Team 定义）、`docs/userguide/source/api/device_setup.rst`（`ncclDevCommRequirements_t` 各字段）
- NCCL 对称内存与 GIN 设计文档：`docs/contrib/GIN/NCCL_Gin_and_Symmetric_Memory/NCCL_Gin_and_Symmetric_Memory.md`（LSA 定义、窗口注册与统一 VA 视图）
- [《NCCL 源码学习笔记》](/notes/nccl-source-study/)：communicator 初始化、设备侧 context、GIN 后端与 QP 参数传递

---

*声明：本文是作者学习 DeepEP 源码过程中的整理笔记，内容基于 DeepEP v2.1.0 与 NCCL master 分支源码核实。如发现表述不准确或遗漏之处，欢迎通过邮件联系指正。*
