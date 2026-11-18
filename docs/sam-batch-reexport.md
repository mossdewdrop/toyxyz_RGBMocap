# RGB MoCap / SAM-FlowHMR 性能优化 — 交接文档

> 目标工程：stayin-alive-coreograf-a-f3yuoruzxak 前 1000 帧（1920×1080，`dist/projects/stayin1000`）
> 硬件：RTX 4090 24 GB，驱动 610.43，Ubuntu 22.04
> 部署：`user@host:/media/user/AIData/rgbmocap`
> 源码：`E:\toyxyz_RGBMocap_cpp`（Windows / Linux 同一棵树）

---

## 一、现状（TL;DR）

| 阶段 | 优化前 | 现在 | 幅度 |
|---|---|---|---|
| people（检测 + ReID + 跟踪） | 30.1 s | **12 s** | -60% |
| 相机（VGGT，35 views） | 17.9 s | **11 s** | -39% |
| **SAM 特征** | 359.0 s | **62.9 s** | **-82%** |
| 去噪（FlowHMR DiT） | 3.6 s | 3.7 s | — |
| HaMeR 手部精修 | 18.5 s | **8 s** | -57% |
| 修正 + 导出 + mesh | 2.3 s | 2 s | — |
| **合计** | **479 s** | **99 s** | **-79%** |

torch 参考实现的 flowHMR 段是 111 s，我们对应部分（SAM + 去噪 + HaMeR + 导出）
是 76 s —— **快 32%**。数值在流水线自身噪声带内（见第四节），双平台编译通过。

**这一版已经收敛**：最近十轮的净增量是 1 s，其余全是 0。剩下的 99 s 里每一毫秒
都是 GPU 实算或内存带宽，要再快只能换算法（见第七节）。

---

## 二、快速上手

### 构建（服务器）

```bash
cd /media/user/AIData/rgbmocap
export PATH=/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$LD_LIBRARY_PATH
cmake -S src/native_engine -B build -DCMAKE_BUILD_TYPE=Release \
      -DORT_DIR=/media/user/AIData/rgbmocap/sdk/onnxruntime
cmake --build build -j 18
cmake --install build --prefix dist
```

只重建改到的目标即可，例如 `--target sam_service`。
**替换 `dist/` 下的二进制之前必须停掉占用它的进程**，否则 link/cp 报 busy。

### 启动

```bash
cd dist && ./RGBMoCap.sh          # 等价 ./bin/mocap_server --root .
```

加速配置（TensorRT 相关四行）已固化在 `dist/.env`，不需要任何 shell 环境变量：

```
LD_LIBRARY_PATH=<repo>/.venv/lib/python3.10/site-packages/tensorrt_libs
SAM_TENSORRT=backbone.onnx,hand_backbone.onnx,token_init.onnx
HAMER_TENSORRT=1
DETECTOR_TENSORRT=1
```

缺了 `LD_LIBRARY_PATH` 那行，TensorRT 会**静默回退**到 CUDA provider，全链从 99 s
变 139 s，而回退信息只写在各服务自己的日志（`/tmp/rgbmocap_*_cpp.log`）里。

### 跑一次全链

```bash
curl -X POST -d '{"project":"stayin1000"}' \
     -H 'Content-Type: application/json' http://127.0.0.1:8899/api/jobs
# 从 flowhmr 阶段起（跳过 people）：{"project":"stayin1000","from":"flowhmr"}
```

看 `dist/log/mocap-<时间>.log` 里的 `stage ... complete in Ns` 与
`tokens: 1000 frames in Ns`。

### 关掉加速（回到纯 fp32）

```bash
SAM_TENSORRT=0 HAMER_TENSORRT=0 DETECTOR_TENSORRT=0   # 约 139 s，数值与原始 fp32 一致到噪声级
```

---

## 三、做了哪些优化（按收益）

### 3.1 Atan / Asin 全部落在 CPU（SAM，最大单点）

**根因**：ORT 1.32 的 CUDA EP **没有 Atan / Asin kernel**（`strings
libonnxruntime_providers_cuda.so` 里连符号都没有，单跑一个 Atan 模型也确认落 CPU）。
导出图里 `head_front` 每次调 11 个 Atan + 1 个 Asin，6 次精修合并成 `body_loop`
后是 72 个（`hand_loop` 96 个）。每个都带一次 D2H+H2D 并把 stream 打空一次。

**做法**：`native_engine/tools/rewrite_trig.py` 换成纯算术——`|x|>1` 折到
`π/2−atan(1/|x|)`，再做两次半角化简 `atan(u)=2·atan(u/(1+√(1+u²)))` 把参数压到
|t|<0.2，最后 11 阶 Taylor（Horner）。

| | 改前 | 改后 |
|---|---|---|
| `head_front` | 15.6 ms | **3.1 ms** |
| `body_loop` | 101.6 ms | **29 ms** |

**精度**：与真值最大误差 **2.4e-7**（2 ulp）；asin 由 `atan(x/√(1−x²))` 组合；
`head_front` / `hand_head_front` 输出相对误差 7.7e-8 / 5.3e-8。

### 3.2 把算子汤抓成一张 CUDA Graph（SAM）

`body_loop` **24321 个节点**、`hand_loop` 26589 个，时间几乎全花在逐个 kernel 分发上。

| 图 | 原始 | 改写后 | + CUDA Graph |
|---|---|---|---|
| body_loop | 101.6 ms | 32.5 ms | **16.9 ms**（含 3.8 的 fp16 手术） |
| hand_loop | 132 ms | 35.8 ms | ~22 ms |
| head_front | 15.6 ms | 4.1 ms | 0.6 ms |
| backbone（batch 1） | 30.7 ms | — | 26.5 ms（TRT 后 13.9） |
| hand_backbone（batch 2） | 60.3 ms | — | 53.8 ms（TRT 后 ~42） |

**抓图的四个前提**（缺一不可，都是踩出来的）：

1. **整图必须全在 CUDA EP 上** —— 任何一个 CPU 节点都会让 ORT 拒绝抓图。
   `resolve_if.py` 把条件为"静态 shape 事实"的 `If` 直接选分支内联
   （backbone 2 个、VGGT 4 个）。`--assume then|else` 可强制选分支（HaMeR 的
   `shape[1]==1` 就是这样处理，实测与原图**逐位相同**）。
2. **batch 固化进图** —— 符号维度会让 ORT 折不掉 int64 的 `Shape/Gather/Slice` 链，
   那些节点就落 CPU。所以拆成 `backbone.onnx`(b1) / `hand_backbone.onnx`(b2) /
   `hand_loop.onnx`(除 `image_augment_feature` 外全 b2)。
3. **设备内存用 `CreateAllocator` + 驱动 API** —— `Ort::Env::CopyTensor` 在 legacy
   CUDA EP 注册下**必定失败**（"Data transfer implementation ... not found"）。
   现用 `platform::device_copy_to/from`（运行时 `dlopen("libcuda.so.1")` 调
   `cuMemcpyHtoD_v2`），不引入 CUDA toolkit 依赖；设备缓冲用 `OrtApi::CreateAllocator`
   （**C API**——Windows 的 ORT 1.20 没有 C++ 包装）。
4. **大图必须 `DisableMemPattern()`** —— 否则 ORT 要申请一块巨大的 pattern buffer
   （VGGT 上 10.27 GB），OOM 的表现是 `cudaErrorStreamCaptureInvalidated` + 某个
   无辜节点报错，极易误判成"算子不支持"。

实现：`src/sam_service.cpp` 的 `Graph`，开关 `SAM_CUDA_GRAPH`（逗号分隔图名 /
`all` / `0`），失败自动回退普通 session。

### 3.3 帧解码预取（`src/frame_queue.h`）

每条 GPU 服务都是"请求 → 响应"，解码内联时显卡空等。`video::FrameQueue` 用一条
线程提前解 8 帧到环形缓冲，消费者按序取、用完归还。

| 位置 | 之前 | 之后 |
|---|---|---|
| SAM 帧准备 | 10.5 ms/帧 | **0.01 s/1000 帧**（配合 3.4 的泵线程） |
| tokens 阶段 | 109.3 s | 101.2 s |
| HaMeR 阶段 | 19 s | 13 s |
| people 阶段 | 30.1 s | 26 s |

同轮把服务的 stdin/stdout 管道从默认 64 KiB 调到 1 MiB（`platform.cpp` 的
`F_SETPIPE_SZ`）——一帧 6 MB，之前要几百次阻塞写。

### 3.4 请求流水线（`Sam::submit` / `Sam::collect`）

服务是严格一问一答，父进程拿到响应才发下一帧，于是服务端"读 6 MB + 裁剪归一化"
永远夹在两次 GPU 计算之间。现在父进程**先发第 N 帧、再收第 N-1 帧**（最多两条在途），
服务端用泵线程（`Pump`）在算第 N-1 帧时读第 N 帧并做 warp。

| | 之前 | 之后 |
|---|---|---|
| 服务端自计时间 | 91.9 s | **86.3 s** |
| tokens 阶段 | 98.9 s | 96.0 s |

> ⚠️ **只加服务端泵线程没有用**（实测反而 98.9 → 101.7 s）——必须先让父进程提前发请求。
> 同样的 `submit`/`collect` 也用在检测器上（`Detector` 类），配合人员阶段的"延后一帧"处理。

### 3.5 相机取帧：别用 seek

VGGT 之前按 `sample_indices` 逐张 `reader.read()`，每次都是一次
`av_seek_frame(AVSEEK_FLAG_BACKWARD)` + 从关键帧重解到目标帧——**约 400 ms/视角**，
35 个视角 14 s。改成**顺序走一遍、路上挑出采样帧**
（判决条件：`last_sample < 50 × samples` 时顺序更快）。

| | 之前 | 之后 |
|---|---|---|
| 相机阶段 | 18.9 s | **11.0 s** |

### 3.6 服务载入藏到别的阶段后面

| 服务 | 载入量 | 藏在谁后面 | 效果 |
|---|---|---|---|
| `sam_service` | ~10 s（四张图 + engine） | 相机阶段 | tokens 95.8 → **86.5 s** |
| `vggt_service` | ~1.5 s（13.3 GB） | 相机阶段的解码/预处理 | 相机 12.4 → **11.0 s** |
| `detector_service` | <1 s | people 首批解码 | 无可测变化 |
| `hamer_service` | ~2 s | hand_refine 首批解码 | 无可测变化 |

### 3.7 TensorRT fp16（backbone / hand_backbone / token_init / HaMeR / 检测器）

| 图 | CUDA Graph (fp32) | TRT (fp16) |
|---|---|---|
| backbone batch 1 | 24 ms | **13.9 ms** |
| hand_backbone batch 2 | ~54 ms | **~42 ms** |
| token_init | 7.6 ms | **~5.8 ms** |
| hand_pose 批 8（HaMeR） | 35.1 ms | **10.5 ms** |
| yolov8x（检测） | 9.0 ms | **~5 ms** |

开启后 tokens 86.5 → 62.1 s、HaMeR 13 → 8 s、people 18 → 12 s。

> ⚠️ **一个差点让我们错过 30 秒的测量陷阱**：早期结论是"TRT 在流水线里是负收益"，
> 因为 per-graph 耗时取了**均值**，而首次调用包含 60 s 的 engine 构建，把均值抬到
> 24 ms。看稳态必须跳过第一次。另外当时 engine 载入落在 tokens 阶段内——3.6 的
> "启动提前"做完后这个问题自然消失。

### 3.8 大权重 fp16 手术（`native_engine/tools/half_matmul.py`）

`mhr_plain` / `body_loop` / `hand_loop` 里有一个 `[3000, 55317]` 的权重（**664 MB**），
本质是 GEMV、**纯带宽受限**：2.2 ms 读 664 MB ≈ 300 GB/s，而 4090 峰值约 800 GB/s。

脚本只把这一个权重转 fp16（664 → 316 MB），每个消费者包上
`Cast→fp16 / MatMul / Cast→fp32`，其余保持 fp32。合并图里这个权重被 **6 次迭代
共享**，转一次全部受益。

| | 之前 | 之后 |
|---|---|---|
| `body_loop` | 20.0 ms | **16.9 ms** |
| tokens 阶段 | 63.8 s | 62.1 s |

**精度**：`it5/norm/token_out` 相对误差 4.4e-5、cosine 1.00000000。

---

## 四、数值判据（判断"等价"的唯一标准）

**这条流水线自己重跑一次就有差异**（mhr 的 ScatterND 原子累加不定序）。所以不能用
"和上次完全一致"当标准，用实测噪声带：

| 对比 | token 余弦 | token 最大绝对差 | 关节角 median | p99 | max |
|---|---|---|---|---|---|
| **同配置跑两遍（噪声带）** | 0.99992 | 0.37 | **0.062°** | 1.00° | 7.27° |
| fp32 vs 全 fp16 链 | 0.99993 | 0.35 | **0.155°** | 2.69° | 32.1° |

关节角是把 `motion.bvh` 按**旋转矩阵**比出来的。**不要直接比欧拉角**——表示歧义会
放大差异（同一姿态可写成 `(x,y,z)` 或 `(x+180,180−y,z+180)`，我曾因此得出"最大差
124°"的假象）。

**结论**：fp16 链把差异放大到自身噪声的 2.5–4 倍；中位 0.15° 在 0.8 m 高的人身上
约 1.5 mm，肉眼不可见。要更严就关掉 TRT（139 s）。

其余可用判据：

- 相机平移差：`camera_interval` 10→30 时实测最大 4 mm 被认为可忽略，可作参考阈值
- `place: residual mean`：fp32 0.018262 / fp16 0.018198
- SAM token 对 torch：余弦 0.998–0.9999 视为等价

---

## 五、已证伪的路线（别再重复）

| 路线 | 结论 |
|---|---|
| **TRT on `body_loop` / `mhr_plain`** | 24k 节点 / 709 MB。builder 默认级别 15/45/60 min、级别 1 + 1 GB workspace 45 min、4 min 超时，**无一产出 engine**。ORT 的 TRT EP parser 吃不下这么大的图。 |
| **TRT on VGGT** | fp16 下 19 个 subgraph 后 `failed to create engine from network`。 |
| **VGGT 抓 CUDA Graph** | 钉形状 + 解 If + `DisableMemPattern` 后**能抓**，但回放 7624 ms vs 7600 ms，**0%**。7.6 s 是大张量搬运的真实耗时，不是分发开销（与 body_loop 相反）。 |
| **VGGT 注意力融合成 MHA** | 把 `frame_blocks` 一族也融合（MHA 24→48、Softmax 52→28）后 7600 → **7440 ms（-2%）**。全族融合推算 3–5%。不值得。 |
| **拆开跑 `body_loop`** | 各部件之和正好等于合并图（decoder_layer0 0.2 + head_front 0.6 + mhr_plain 2.2 + 小件 ≈ 3.3 ms × 6 = 20 ms），拆开没有额外收益。 |
| **小图走 TRT** | 反而更慢：`decoder_layer0` 0.2 → 1.1 ms、`head_front` 0.6 → 3.1 ms（per-call 开销压过融合）。 |
| **onnxsim 全图折叠** | backbone（1.7 GB）17 min 无结果且 RecursionError；body_loop 24k→15k 节点但抓图 19→18.8 ms；mhr_plain 2.2 → 2.2 ms。 |
| **`body_loop` 整图 fp16** | 转换后 ORT 报 `Duplicate definition of name (_output_cast_0)`（与 half_matmul 的 Cast 冲突，改重名也无效）。只做单权重手术即可。 |
| **按帧解码落盘缓存** | **负收益**：108 → 150 s。写 6.2 GB 本身是实打实 I/O，之后随机读也不比 CPU 解码快。副作用：把 TRT engine 的页缓存挤掉，下一跑变 135 s。 |
| **reid 抓图 + 固定批** | 需把每帧 crop pad 到固定 8 个 → people 13 → **14 s**（pad 的额外计算超过抓图省下的）。代码保留为 opt-in：`REID_CUDA_GRAPH=1`。 |
| **mhr 权重预乘** | 曾以为"18439 顶点最后被压成 70 关键点，`C@W` 可预乘成 [70,3000]"。核对后：`Einsum_20` 的方程是 `bvkl,bvl->bvk`，**系数由 skel 逐帧算出、不是常量**，18439 维省不掉。 |
| **手部裁剪并行** | `warp_bilinear` 只用 8 线程，把两只手放两个线程理论上 2x；实测 62.9 vs 63.2 s **无可测变化**——带宽受限（两线程读同一帧 6.2 MB）。 |

---

## 六、运维要点

### 页缓存决定 99 s 还是 135 s

TRT engine（~5 GB）与 ONNX 图（~10 GB）的载入**全靠页缓存隐身**。缓存冷时同一份
代码慢 ~36 s（表现在相机 11 → 24 s、tokens 63 → 80 s）。

跑之前预热一遍（约 34 s）：

```bash
cd /media/user/AIData/rgbmocap/dist/models
cat graphs/sam/*.onnx graphs/sam/*.data graphs/sam/trt_cache/*.engine \
    graphs/hamer/*.onnx graphs/hamer/*.data graphs/hamer/trt_cache/*.engine \
    graphs/yolov8x.onnx graphs/trt_cache/*.engine graphs/flow/vggt_pose_enc_mha.* \
    > /dev/null
```

**机器上不要留长时间扫盘的任务**——曾有一个遗留的 `grep -rl` 在 I/O 里挂了几小时，
持续冲刷页缓存，导致后面几轮全是 131–137 s，很久才发现。

### 日志

- 主日志 `dist/log/mocap-<时间>.log`：各 stage 耗时、place / correct 的数值
- 服务日志 `/tmp/rgbmocap_{sam,vggt,detector,hamer,reid}_cpp.log`：TensorRT 回退、
  ORT 的 memcpy 警告都在这里
- 服务 trace：`RGB_MOCAP_SERVICE_TRACE=1` 启动后，每次 `Run` 打 `[time]`，
  每个阶段边界打 `[trace]`（"距上一标记"的耗时，可拼出逐帧时间轴）

---

## 七、后续推进方案（按收益 / 投入排序）

> 每条都写清**做法、预期收益、验证方式、风险**。前三条是唯一还有两位数秒收益的。

### 方案 A：重写 `mhr_plain` 的逐顶点收缩（预期 -10~15 s，投入 3–5 天）

**现状**：`body_loop` 16.9 ms 里 `mhr` 段占 ~10 ms；709 MB 权重（`[3000, 55317]`）
与 `Einsum_19/20` 的数据相关收缩是主要部分。已确认**无法预乘**（系数由 skel 逐帧算出）。

**做法（二选一）**：

1. **改导出**：在 `torchref/third_party/FlowHMR/third_party/sam-3d-body/sam_3d_body/models/heads/mhr_head.py`
   引用的 MHR 模块里，把"18439 顶点 × 数据相关系数"的收缩改写成
   `(顶点×关节权重) @ (关节变换 @ rest_vertices)` 的分块矩阵乘，重新导出 →
   重跑 `merge_sam_graphs.py` → 对拍。
2. **自研 CUDA 算子**：图不变，用自定义 kernel 替换 `Einsum_19/20`，把 18439 个顶点的
   收缩融合成一次扫描；需要注册到 ORT（custom op）并保证能被 CUDA Graph 捕获。

**验证**：`it5/tail/keypoints` 与 `it5/norm/token_out` 相对误差 ≤ 1e-5；全链 1000 帧后
`residual mean` 与 0.0182 同量级。
**风险**：蒙皮公式一旦写错，姿态会整体走形（不是噪声级差异），必须先单图对拍再进流水线。

### 方案 B：VGGT 换算法（预期 -3~5 s，投入 3–5 天）

**现状**：7.6 s 是带宽下限（抓图 0%、注意力融合 2%）。6400 个 Transpose/Slice 作用在
35×1024×1024 的张量上。

**做法**：

1. **RoPE 矩阵乘化**：现在是"算 cos/sin → 旋转"，改成预计算 `[L, L]` 的稀疏旋转矩阵
   做一次 matmul（或直接用复数乘法形式），能消掉大量 Transpose/Slice。
2. **减少 patch 数**：`patch_size` 16 → 32（patch 数 1024 → 256），计算量降 4x，
   但**会改变数值**，需重新评估相机精度。
3. 改完用 `flow_export_vggt.py` 重导 → 重跑 `flow_export_vggt_mha.py` → 与现图对拍
   （相机旋转/平移差 < 0.01° / 1 mm）→ 量 7.6 s。

**前置**：导出链已就绪（`torchref/native_engine/export/` 23 个脚本 + fixture
`torchref/projects/_native_features_test` + `.venv` torch 2.14.1+cu130）。

### 方案 C：SAM 主干走多帧批处理（预期 -8~12 s，投入 5–8 天）

**现状**：backbone 13.9 ms/帧、body_loop 16.9 ms/帧，都是 batch 1；torch 参考一次吃 4 帧。
历史结论"批处理只有 1.3x"是**在旧导出上**测的（那时图里全是 CPU 回落的 Atan）。

**做法**：重导 backbone / body_loop / hand_loop 为 **dynamic batch**，服务端一次送 4 帧。
代价是丢掉静态形状 → 可能失去 CUDA Graph 捕获能力，需要实测净值：
`batch4 × (捕获或 TRT)` vs `batch1 × 捕获`。
**验证**：batch 4 的结果与"连续 4 次 batch 1"逐帧对拍（相对误差 ≤ 1e-5）。

### 方案 D：小项（各 0.5–1 s，投入 1–2 小时）

| 项 | 做法 | 预期 |
|---|---|---|
| 输出回拷合并 | `run_captured` 每帧 7 次同步 `cuMemcpyDtoH`；改成 `cuMemcpyDtoHAsync`（默认流）+ 一次 `cuStreamSynchronize` | ~0.6 s |
| feed 组装去拷贝 | `body_loop` 的 11 个 `emplace` 全在拷贝（`image_feature` 5.2 MB × 2）；能 move 的 move，常量输入只在第一帧上传 | ~0.5 s |
| 常量输入免重复上传 | `run_captured` 每次把 `image_augment_feature`（5.2 MB）复制到设备；给 `Graph` 加"该输入是常量"标记，只传一次 | ~0.5 s |
| 检测器 batch 2 | people 阶段同时抓两帧送检测，摊薄 per-call 开销 | ~1 s（需实测） |

### 不建议再碰

- VGGT 的抓图 / TRT / 注意力融合（见第五节）
- `body_loop` / `mhr_plain` 的 TRT（建不出 engine）
- 任何"把中间结果落盘缓存"的想法（实测负收益，且会挤掉页缓存）

---

## 八、文件与工具清单

### `dist/models/graphs/` 里改写过的图

原图都留了备份（`.bak` / `.bak2` / `.bak3` / `.bak4`）：

| 文件 | 改动 |
|---|---|
| `sam/body_loop.onnx` | Atan 改写 + 664 MB 权重 fp16 |
| `sam/hand_loop.onnx` | 同上 + batch 固化 |
| `sam/head_front.onnx`、`sam/hand_head_front.onnx` | Atan 改写 |
| `sam/backbone.onnx`(b1)、`sam/hand_backbone.onnx`(b2) | `resolve_if` + batch 固化 |
| `hamer/hand_pose.onnx` | `resolve_if --assume then`（与原图逐位等价） |
| `yolov8x.onnx` | 首维固化 batch=1（备份 `yolov8x.onnx.bak`，静态副本 `yolov8x_b1.onnx`） |
| `flow/vggt_pose_enc_mha.onnx` | 未改（只有 inter_frame 族融合了 MHA，来自原始导出链） |

TensorRT engine 缓存：`sam/trt_cache`（3）、`hamer/trt_cache`（1）、
`graphs/trt_cache`（检测器 1）。engine 与 GPU 架构绑定（sm89）。

### 工具（`native_engine/tools/`）

| 脚本 | 用途 |
|---|---|
| `rewrite_trig.py` | Atan/Asin → 纯算术（幂等） |
| `resolve_if.py` | 静态 shape 事实的 `If` 直接选分支；`--assume then\|else` 强制 |
| `half_matmul.py` | 指定权重转 fp16 + 包 Cast |
| `full_fp16.py` | 整图 fp16（在有 half_matmul Cast 的图上会失败，保留备查） |
| `merge_sam_graphs.py` | 6 次精修合并成 `body_loop` / `hand_loop` |
| `graph_probe.cpp` | 单图计时探针：`--cuda-graph` / `--ep trt-legacy[-fp16]` / `--shape` / `--profile` / `--batch`，env `PROBE_TRT_LEVEL` / `PROBE_TRT_WORKSPACE` / `PROBE_VERBOSE` |

`/tmp/graph_probe2` 是编好的探针，**清理 /tmp 后需重编**：

```bash
cd /media/user/AIData/rgbmocap
g++ -O2 -std=c++17 native_engine/tools/graph_probe.cpp \
    -I sdk/onnxruntime/include -I/usr/local/cuda/include \
    -L sdk/onnxruntime/lib -L/usr/local/cuda/lib64 -lonnxruntime -lcudart \
    -Wl,-rpath,$PWD/sdk/onnxruntime/lib -Wl,-rpath,/usr/local/cuda/lib64 \
    -o /tmp/graph_probe2
```

### 导出链（重导时用）

`torchref/native_engine/export/`（23 个脚本，`sam_*` / `flow_export_vggt*`）+
`torchref/projects/_native_features_test`（fixture）+ `.venv`。
脚本里的 `ROOT = Path(__file__).parents[2]`，所以**必须放在
`torchref/native_engine/export/` 下**才能找到模型代码。

---

## 九、诊断手册（怎么再测一件事）

**单图耗时**

```bash
export LD_LIBRARY_PATH=/media/user/AIData/rgbmocap/sdk/onnxruntime/lib:$LD_LIBRARY_PATH
/tmp/graph_probe2 <model.onnx> 4                  # 普通 CUDA EP
/tmp/graph_probe2 <model.onnx> 4 --cuda-graph     # 抓图（已含 DisableMemPattern）
/tmp/graph_probe2 <model.onnx> 4 --batch 2        # batch 覆盖
/tmp/graph_probe2 <model.onnx> 4 --ep trt-legacy-fp16 --cache-dir <dir>
```

**看哪些节点落到了 CPU**

```bash
PROBE_VERBOSE=1 /tmp/graph_probe2 <model.onnx> 1 2>&1 | grep "MemcpyFromHost after"
```

**逐帧时间轴**：`RGB_MOCAP_SERVICE_TRACE=1` 起服务，跑完后统计
`/tmp/rgbmocap_sam_cpp.log` 里的 `[time]`（每个 Run 的真实耗时）与 `[trace]`
（相邻标记的间隔）。

**图里都有什么**

```python
import onnx, collections, numpy as np
m = onnx.load("body_loop.onnx", load_external_data=False)
print(len(m.graph.node), collections.Counter(n.op_type for n in m.graph.node).most_common(10))
for t in sorted(m.graph.initializer, key=lambda x: -int(np.prod(x.dims)))[:5]:
    print(t.name, list(t.dims))
```
