基于深度学习的工业零件表面缺陷检测
面向 NEU-DET 钢板表面六类缺陷（裂纹 crazing、夹杂 inclusion、斑块 patches、麻点 pitted_surface、氧化皮 rolled-in_scale、划痕 scratches），同时验证分类与检测两条技术路线，并在检测分支上引入 Swin Transformer 窗口自注意力做结构改进，最终选用 ResNet18 分类模型部署为网页演示系统。

1. 项目简介
工业零件表面缺陷检测是制造业质量控制的关键环节，目前不少产线仍依赖人工目检，效率低、标准不一致。本项目以钢板表面缺陷图像为对象，给出两条可对比的深度学习方案：
分类路线：ResNet18 + ImageNet 预训练迁移 + 自定义双层分类头，判断图像所属缺陷类别；
检测路线：YOLOv8n 基线，以及在 P3 单层、P3/P4/P5 三层分别插入 Swin Transformer 块的两种改进模型，输出缺陷类别与边界框。
三组检测模型在同一数据划分与超参下对照训练，并逐类比较 AP。综合精度、推理速度与部署成本后，最终选用 ResNet18 作为网页端部署模型，用 Streamlit 搭建界面：上传一张图像，即可返回中文 / 英文缺陷类别、置信度、六类概率分布与明细表。
2. 数据集
采用 NEU-DET 钢材表面缺陷数据集，六类缺陷，划分比例为 8 : 2：
划分
图像数
标注框数
训练集 train
1620
3743
测试 / 验证集 test
180
446

标注为 VOC 格式的 xml，需转换为 YOLO 的 txt（归一化中心点 + 宽高）：
python xml_to_txt.py

data/data.yaml 中的路径为训练机上的绝对路径，换机器后请改成自己的数据集目录。
3. 方法
3.1 ResNet18 分类模型
迁移学习：加载 ImageNet 预训练权重，冻结前 8 层（主干全部参数，requires_grad = False），仅训练自定义分类头，缓解小样本过拟合、加速收敛；
分类头改造：把原来的单层 512 → 6 线性层替换为 512 → 256 → 6 两层结构并加 ReLU，渐进式降维以减少中间特征损失，并引入非线性；
数据准备：训练集做随机裁剪与随机水平翻转增强，验证集只做固定尺寸裁剪与标准化，保证评估稳定。
3.2 YOLOv8n 检测基线
单阶段、Anchor-Free：主干 Conv + C2f 逐级下采样得到 P3/P4/P5 三层特征，颈部 FPN + PAN 双向融合，解耦检测头在三尺度上分别输出分类得分与边界框，回归采用 16 区间离散化（DFL），正样本分配用任务对齐分配器（TAL），推理阶段按类别做 NMS。输入 640×640，nc = 6。
3.3 Swin Transformer 改进
改造发生在 ultralytics/cfg/models/v8/ 的 yaml 层定义上，把一个 C2f 直接换成 SwinTransformer 模块：
模块外部保留两条 1×1 卷积分支（一路进 Swin 块、一路直连），拼接后由第三个 1×1 卷积压回原通道，保证颈部 Concat 的通道数不变；模块内部隐藏通道取输出通道的一半，头数取「隐藏通道 / 32」；
窗口 8×8、相邻层平移 4 格（W-MSA / SW-MSA 交替），带相对位置偏置；特征图边长不能被 8 整除时（如 P5 的 20×20）先零填充到 24×24，算完裁回；
一层版：仅替换 P3（第 4 层，80×80×64，隐藏 32 通道、1 头、6 层）；
三层版：再替换 P4（第 6 层，40×40×128，隐藏 64、2 头、6 层）与 P5（第 8 层，20×20×256，隐藏 128、4 头、3 层）。
配置文件：yolov8_one_swinTrans.yaml、yolov8_three_swinTrans.yaml；模块实现在 ultralytics/nn/modules/conv.py（SwinTransformer、SwinTransformerBlock、SwinTransformerLayer、WindowAttention）。
4. 结果
4.1 检测模型对比（验证集，最优权重口径）
模型
P / %
R / %
mAP50 / %
mAP50-95 / %
参数量
GFLOPs
单图推理
YOLOv8n 基线
70.7
70.3
74.3
39.5
3.13 M
8.6
11.5 ms
+ 一层 Swin（P3）
71.8
71.0
77.6
41.8
3.00 M
9.0
2.7 ms
+ 三层 Swin（P3/P4/P5）
74.7
68.5
77.5
41.7
2.84 M
23.6
2.9 ms

一层 Swin 把 mAP50 从 74.3% 提到 77.6%（+3.3），提升集中在难检类：麻点 71.6→80.8（+9.2）、裂纹 47.6→56.0（+8.4）、氧化皮 64.5→70.2（+5.7）；
三层 Swin 进一步把精确率提到 74.7%（+2.9）、划痕 81.2→84.8、夹杂 84.3→87.0，但召回与 mAP 与一层相当，计算量从 9.0 涨到 23.6 GFLOPs，成本明显上升。
4.2 分类别 AP50 对照
类别
基线
一层 Swin
三层 Swin
patches（斑块）
92.2
93.4
93.4
scratches（划痕）
85.3
81.2
84.8
inclusion（夹杂）
84.4
84.3
87.0
pitted_surface（麻点）
71.6
80.8
75.8
rolled-in_scale（氧化皮）
64.5
70.2
71.9
crazing（裂纹）
47.6
56.0
52.2

4.3 分类模型
ResNet18 + 自定义分类头在验证集上准确率 98.06%，各类 F1 均不低于 0.95；氧化皮的精确率与召回率均为 100%。综合精度、速度与部署成本，最终选用该模型搭建网页演示。
5. 目录结构
NEU-DET-with-yolov8-main/
├─ ultralytics/                     # YOLOv8 框架源码（含 Swin、GAM 等改进模块）
│  ├─ nn/modules/conv.py            # SwinTransformer / WindowAttention 等实现
│  └─ cfg/models/v8/
│     ├─ yolov8.yaml                # 基线
│     ├─ yolov8_one_swinTrans.yaml  # 一层 Swin（P3）
│     └─ yolov8_three_swinTrans.yaml# 三层 Swin（P3/P4/P5）
├─ data/
│  ├─ NEU-DET/{train,test}/{images,labels}
│  └─ data.yaml                     # 六类名与数据路径
├─ xml_to_txt.py                    # VOC xml → YOLO txt
├─ train_final.py                   # 检测训练入口
├─ classify/                        # ResNet18 分类：训练、权重、评估（自行放置）
├─ app.py                           # Streamlit 网页演示
├─ runs/                            # 训练输出：weights/ 曲线/ 混淆矩阵
└─ requirements.txt

classify/ 与 app.py 为分类分支与界面代码，按本机实际文件名对应放置。
6. 环境与安装
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install streamlit pillow matplotlib             # 网页演示与可视化

Python ≥ 3.9，PyTorch（按显卡 CUDA 版本安装），其余依赖见 requirements.txt；
训练在单卡上进行，检测默认 imgsz=640、epochs=400、batch=16、SGD（lr0=0.01、momentum=0.937、weight_decay=5e-4），训练集 mosaic 开启，最后 10 轮关闭。
7. 快速开始
7.1 训练检测模型
# 基线 YOLOv8n
python train_final.py

# 一层 Swin（P3）
yolo detect train model=ultralytics/cfg/models/v8/yolov8_one_swinTrans.yaml \
  data=data/data.yaml pretrained=yolov8n.pt epochs=400 imgsz=640 batch=16 device=0

# 三层 Swin（P3/P4/P5）
yolo detect train model=ultralytics/cfg/models/v8/yolov8_three_swinTrans.yaml \
  data=data/data.yaml pretrained=yolov8n.pt epochs=400 imgsz=640 batch=16 device=0

早停策略：基线 patience=100，改进模型 patience=50。训练日志、曲线、混淆矩阵与 weights/best.pt 均写入 runs/。
7.2 推理
yolo detect predict model=runs/detect/train/weights/best.pt source=path/to/image.jpg imgsz=640

7.3 网页演示
streamlit run app.py

界面流程：上传图像 → ResNet18 加载并推理 → 展示中文 / 英文缺陷类别、置信度百分比、六类概率分布柱状图与明细表。
8. 复现要点
data/data.yaml 与 train_final.py 中的路径需按本机目录修改；
权重文件（*.pt）、runs/、data/NEU-DET/ 体积较大，建议不入库，用 Release 或网盘单独提供；
三层 Swin 版本显存与耗时约为基线 2.6 倍，单卡 8 GB 以下建议先跑一层版本；
本文数据均为验证集口径、取自各次训练的最优权重 best.pt，过程 CSV 中的中间值不作为结论依据。
9. 团队与致谢
课程：重庆大学《人工智能基础》课程设计
小组成员：汪思悦（汇报与网页实现）、卫英俊、许帆、陈柳伶、朱刘淼
检测框架基于 Ultralytics YOLOv8，Swin Transformer 结构参考 Liu et al., Swin Transformer: Hierarchical Vision Transformer using Shifted Windows, ICCV 2021
数据集：NEU-DET（Northeastern University Surface Defect Database）
10. 许可
本仓库包含 Ultralytics YOLOv8 源码，遵循其 AGPL-3.0 许可；本项目的改进代码与文档同样以 AGPL-3.0 发布，商用或二次分发请遵守该协议要求。
11. 引用
@inproceedings{liu2021swin,
  author    = {Liu, Ze and Lin, Yutong and Cao, Yue and Hu, Han and Wei, Yixuan and Zhang, Zheng and Lin, Stephen and Guo, Baining},
  title     = {Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021},
  pages     = {10012--10022}
}
