### YOLO模型微调指南：检测道路标志和物体
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fa2de66b7eef4153922de2d55a5fee2d.png)

目标检测是计算机视觉中的一个重要任务，而YOLO（You Only Look Once）因其速度和准确性而备受青睐。本指南将带你了解如何微调一个YOLO模型，以检测各种道路标志和物体，如车辆、行人、不同颜色的交通灯、人行横道、速度限制标志、禁止标志和警告标志。本指南适用于使用Linux的用户，对于Windows用户，Poetry和CUDA的安装可能会有所不同。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7ed83ad01c724172a7f78b68bd64fab8.png)

### 选项1：测试完成的模型

如果你只是想测试一个已经训练好的模型，可以按照以下步骤操作：

1. **克隆仓库**：
   ```sh
   git clone https://github.com/Mkoek213/road_detection_model.git
   cd road_detection_model
   ```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fde794cd3548413b8c8aaa2749502008.png)

2. **检查文件夹**：
   - `Models` 文件夹包含已训练的模型。
   - `test_images` 文件夹包括用于评估的测试视频。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/16a5963044ed4582948d669ca89b1f64.png)

3. **运行代码**：
   - 导航到 `road_detection_model/road_detection_model` 目录。
   - `live.py` 脚本可以运行模型，无论是实时网络摄像头输入还是静态视频文件。
   - 你可以将设置参数设置为 `'live'` 用于网络摄像头或 `'static'` 用于视频，并根据需要提供你的视频文件路径。
   - 该脚本还包括指定模型路径、类别名称和其他参数的说明。

   ```python
   from ultralytics import YOLO
   import cv2

   # 加载训练好的模型
   model = YOLO('path/to/your/model.pt')

   # 初始化摄像头
   cap = cv2.VideoCapture(0)  # 使用0表示默认摄像头

   while True:
       ret, frame = cap.read()
       if not ret:
           print("未能获取帧。")
           break

       # 进行推理
       results = model(frame)

       # 绘制结果
       annotated_frame = results[0].plot()

       # 显示输出
       cv2.imshow('YOLO 推理', annotated_frame)

       # 按ESC键退出
       if cv2.waitKey(1) == 27:
           break

   # 释放摄像头并关闭所有OpenCV窗口
   cap.release()
   cv2.destroyAllWindows()
   ```

### 选项2：自己训练模型

#### 1. 设置你的环境
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f4a11b77250542889b4bea95afce611e.png)

##### 安装Poetry
Poetry是Python中用于依赖管理和打包的工具，它将帮助我们有效地管理项目的依赖关系。Pipx用于在虚拟环境中隔离的同时全局安装Python CLI应用程序。

```sh
# 安装Poetry
pipx install poetry

# 克隆项目仓库

cd road_

# 使用Poetry安装依赖项
poetry install

# 启动虚拟环境
poetry shell
```

##### 将虚拟环境添加到Python内核
要在Jupyter笔记本中使用你的虚拟环境，需要按照以下步骤操作：

```sh
python -m pip install --upgrade pip
pip install ipykernel
python -m ipykernel install --user --name="your_venv_name"
```

确保你将内核更改为虚拟环境。

##### 安装CUDA和cuDNN进行GPU训练
1. **安装CUDA Toolkit**：
   访问NVIDIA CUDA Toolkit下载页面，选择你的操作系统。按照提供的安装说明进行。

2. **安装cuDNN**：
   访问NVIDIA cuDNN下载页面，下载与你的CUDA安装兼容的版本。按照提供的安装说明进行。

#### 2. 下载数据

##### 下载连续预训练阶段所需的数据
下载模型连续预训练（在已经训练过的模型上进行迁移学习）所需的数据（来自汽车摄像头的公开可用图像，以及用于检测汽车、人员、交通标志等的标签）：

```sh
# 下载BDD100K数据集
wget https://dl.cv.ethz.ch/bdd100k/data/100k_images_val.zip


# 解压文件
unzip 100k_images_val.zip
unzip 100k_images_test.zip
unzip 100k_images_train.zip
unzip bdd100k_det_20_labels_trainval.zip

# 移动文件
mkdir -p ~/road_detection_model/notebooks/data
mv ~/Downloads/bdd100k ~/road_detection_model/notebooks/data/
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b710a2f4f8b84fe0b481cc52f4d5bad7.png)

##### 下载微调阶段所需的数据
你需要的微调阶段数据库，可以从Kaggle下载：

```sh
# 下载数据集


# 解压文件
unzip archive.zip

# 移动文件
mkdir -p ~/road_detection_model/road_detection_model/datasets
mv ~/Downloads/road_detection ~/road_detection_model/road_detection_model/datasets
```

#### 3. 处理数据

要使用下载的BDD100K数据库训练我们的模型，我们需要将标签和文件夹结构格式化为YOLO模型接受的格式。当使用Ultralytics YOLO格式时，按照以下方式组织你的训练和验证图像和标签：

标签结构如下：
```
<class_id> <X> <Y> <Width> <Height>
```

要准备BDD100k数据库数据以训练YOLO模型：

1. **启动Jupyter Notebook**：
   确保你激活了你打算用于这个项目的虚拟环境。打开笔记本：

   ```sh
   jupyter notebook
   ```

2. **编译代码**：
   导航到 `notebooks` 文件夹并打开名为 `data_processing.ipynb` 的文件。逐个执行笔记本单元格，确保每个函数编译并成功运行。特别注意 `coco_to_yolo` 函数：

   - 对于训练数据，设置配置并运行单元格。
   - 对于验证数据，在运行单元格之前，注释掉训练数据配置并取消注释验证数据配置。

按照这些步骤，BDD100k数据集将被处理并准备好用于YOLO模型训练。

#### 4. 连续预训练YOLO模型
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ff644b0919bb40a1b0ff28d031bbc363.png)

在 `road_detection_model/road_detection_model` 文件夹中，打开 `train.py` 文件。

要执行连续预训练，取消注释标记为“Pre-training stage”的块，并注释掉标记为“Fine-tuning stage”的块。使用 `time` 参数，你可以为训练设置特定时长。我训练模型42小时，结果是69个周期。你可以在 `road_detection_model/road_detection_model/runs/detect/train2` 文件夹中找到我用于训练的参数。

在训练期间，监控GPU使用情况很有帮助，因为模型训练应该大量使用GPU。你可以使用以下命令进行：

```sh
watch nvidia-smi  # 实时统计
nvtop  # 交互式图形概览
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0f2ddb3dd7c84110abe75df228c8483c.png)

#### 5. 在自定义数据集上微调预训练的YOLO模型

在 `road_detection_model/road_detection_model` 文件夹中，打开 `train.py` 文件。

要执行微调，取消注释标记为“Fine-tuning stage”的块，并注释掉标记为“Pre-training stage”的块。由于在过去100个周期中没有改进（耐心参数），训练提前停止。在511周期观察到最佳结果，并在18小时内完成了611个周期。

完成模型的选定指标可以在 `road_detection_model/road_detection_model/runs/detect/val2` 目录中找到所有验证指标的已训练模型。

#### 模型性能指标

- **平均精度均值（mAP）**：衡量所有类别和IoU阈值的整体检测准确性。对于我们的模型，mAP是0.443。
- **IoU=0.50时的平均精度（AP50）**：在IoU阈值为0.50时的精度分数，为模型的准确性提供标准评估。我们模型的AP50是0.732。
- **F1分数**：平衡精确度和召回率，提供单一的性能分数。所有类别的平均F1分数是0.732。

#### 评估模型

在 `road_detection_model/road_detection_model` 目录中，你会找到 `validate.py` 文件，它允许你在测试数据集上评估你的训练模型。

```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('path/to/your/fine_tuned_model.pt')

# 初始化摄像头
cap = cv2.VideoCapture(0)  # 使用0表示默认摄像头

while True:
    ret, frame = cap.read()
    if not ret:
        print("未能获取帧。")
        break

    # 进行推理
    results = model(frame)

    # 绘制结果
    annotated_frame = results[0].plot()

    # 显示输出
    cv2.imshow('YOLO 推理', annotated_frame)

    # 按ESC键退出
    if cv2.waitKey(1) == 27:
        break

# 释放摄像头并关闭所有OpenCV窗口
cap.release()
cv2.destroyAllWindows()
```

### 总结

要准备BDD100k数据库数据以训练YOLO模型：启动Jupyter Notebook：确保你激活了你打算用于这个项目的虚拟环境。打开笔记本：导航到notebooks文件夹并打开名为`data_processing.ipynb`的文件。编译代码：逐个执行笔记本单元格，确保每个函数编译并成功运行。特别注意coco_to_yolo函数：对于训练数据，设置配置并运行单元格。对于验证数据，在运行单元格之前，注释掉训练数据配置并取消注释验证数据配置。按照这些步骤，BDD100k数据集将被处理并准备好用于YOLO模型训练。
4. 连续预训练YOLO模型在`road_detection_model/road_detection_model`文件夹中，打开train.py文件。要执行连续预训练，取消注释标记为“Pre-training stage”的块，并注释掉标记为“Fine-tuning stage”的块。使用time参数，你可以为训练设置特定时长。我训练模型42小时，结果是69个周期。你可以在`road_detection_model/road_detection_model/runs/detect/train2`文件夹中找到我用于训练的参数。在训练期间，监控GPU使用情况很有帮助，因为模型训练应该大量使用GPU。你可以使用以下命令进行：`watch nvidia-smi # real-time statnvtop # interactive, graphical overview`完成模型的选定指标
你可以在`road_detection_model/road_detection_model/runs/detect/val`目录中找到所有验证指标的已训练模型。预训练阶段后的混淆矩阵混淆矩阵显示模型对每种物体类型的分类准确性：

```cpp
在这里插入代码片
```
在`road_detection_model/road_detection_model`目录中，你会找到validate.py文件，它允许你在测试数据集上评估你的训练模型。平均精度均值（mAP）：衡量所有类别和IoU阈值的整体检测准确性。对于我们的模型，

 - mAP是0.443IoU=0.50时的平均精度（AP50）

：

 - 在IoU阈值为0.50时的精度分数，为模型的准确性提供标准评估
 - 我们模型的AP50是0.732F1分数：平衡精确度和召回率，提供单一的性能分数。所有类别的平均F1分数是0.732

