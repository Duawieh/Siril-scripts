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

本仓库只放单文件的 `.ssf` 或 Python 脚本。多文件的 Python 项目放在各自的仓库里，
在 `%APPDATA%\siril\scripts\` 放一个几行的启动器，由它指向那个仓库的检出目录再执行。

#### 流星检测（Meteor Monitor）

**已迁移到独立仓库**：<https://github.com/Duawieh/Siril-Meteor-Monitor>

在 light 序列里自动找流星轨迹，带 Siril 插件界面。上面那段“启动器指向仓库目录”的做法
就是从它开始的；安装方法见该仓库的 README。