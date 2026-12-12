# Siril-scripts —— 给 Siril 提供自动化预处理脚本

推荐运行环境：**Siril >= 1.3.4**。

---

### 使用方法

把 `.ssf` 丢进 Siril 的脚本目录，重启或执行 `reloadscripts` 后在“脚本”菜单里出现。

### 脚本内容

#### `OSC_Preprocessing_withDarkFlat.ssf`

自动化预处理彩色**有辉光相机**或**长曝光平场**拍摄的素材。

##### 需要准备的文件
```text
Home/
├── lights/       亮场
├── darks/        暗场
├── flats/        平场
└── darkflats/    暗平场
```

#### `Mono_Preprocessing_withDarkFlat.ssf`

自动化预处理单通道**有辉光相机**或**长曝光平场**拍摄的素材。

##### 需要准备的文件
```text
Home/
├── lights/       亮场
├── darks/        暗场
├── flats/        平场
└── darkflats/    暗平场
```

#### `OSC_Preprocessing_withDarkFlat_WithoutDebayer.ssf`

自动化预处理彩色**有辉光相机**或**长曝光平场**拍摄的素材，但不进行解拜耳、对齐和叠加，用于后续**拆分 CFA 通道**。

##### 需要准备的文件
```text
Home/
├── lights/       亮场
├── darks/        暗场
├── flats/        平场
└── darkflats/    暗平场
```

---

### Python 脚本

Python 脚本不能直接把源码丢进脚本目录——那样每次改代码都要重新复制一遍。
做法是在 `%APPDATA%\siril\scripts\` 放一个几行的启动器，由它把仓库目录加进 `sys.path`
再执行真正的脚本。

```bash
# 以 Meteor-Monitor 为例
copy Meteor-Monitor\MeteorMonitor.py "%APPDATA%\siril\scripts\"
```

启动器里只有一个 `REPO_DIR` 常量需要按你的克隆位置改，或者设环境变量 `SIRIL_SCRIPTS_REPO`。

#### `Meteor-Monitor/`

在 light 序列里自动找**流星 / 卫星轨迹**。逐帧检测，不依赖堆栈，所以跟踪漂移、场旋、
蒙光渐变和天光变化都不影响结果。可以直接扫描 Siril 当前打开的序列，双击结果在 Siril 里打开对应帧。

依赖 `numpy` 和 `opencv-python`（Siril 自带的 venv 里通常已有）。另有一个浏览器调参面板和纯命令行模式，
用法见 `Meteor-Monitor/README.md`。