# 环带谐衍射光学系统的阶次–拓扑感知 Levenberg–Marquardt 设计

**Jianying Chen**, **Qu Su**, **Bin Fan**

[English](README.md) · 中文

几何点列大小相近的两枚环带透镜，成像对比度却可能相差很大。**EADLD** 在优化完整光学处方时，约束轴上相邻环带的平均光程差，使其在设计波长下保持指定的相位关系。

![USAF 1951 分辨率靶、无约束与有约束的模拟成像、点扩散函数及轴上 MTF](docs/assets/branch_imaging_550nm.png)

**成像对比 · Fig. S22**　550 nm 轴上，五组配对设计在 50 lp/mm 处的平均模拟 MTF 从 **0.058 提高到 0.808**。两幅靶标像采用相同的线性亮度标尺。改善与波长有关：在 656.3 nm 处，同一指标由 0.048 降至 0.010。

## 光程分支约束改变了什么？

单片焦距 100 mm，F/5.6，谐波阶次 *M* = 29，共 25 个环带。每组环带设计从相同处方出发，均有 77 个自由变量，区别在于最终精修时是否施加完整系统光程分支等式约束。

<p align="center">
  <img src="docs/assets/singlet_comparison.png" width="610" alt="传统非球面与两种环带单片的几何点列、性能指标和面型对比">
</p>

**单片对照 · Fig. 3**　无约束和有约束设计在 48 个留出视场–波长节点上的平均几何 RMS 半径分别为 **4.258 和 4.289 µm**，而五组最大绝对分支误差的均值从 **138.82 µm 降至 4.57 nm**。传统双面非球面有 11 个自由变量，用于比较不同光学架构。

## 设计流程

![玻璃与阶次筛选，以及固定环带拓扑下的受约束 LM 精修](docs/assets/design_workflow.png)

**方法 · Fig. 1**　谐波阶次决定环带边界和数量。外层检查最小环带宽度，按两个波段端点中的最大阶次失配从小到大排列可行的材料–阶次组合。内层固定环带边界，通过完整系统光线追迹，联合优化环带面与常规折射面的连续参数。

目录预筛覆盖 104 种 Ohara 玻璃和 51 个阶次（*M* = 10–60），5,304 个组合中有 5,096 个满足 20 µm 最小环带宽度要求。配对优化的阶次来自独立的固定玻璃候选筛选，并非对 5,304 个组合逐一优化后的排名。

## 运行示例

在仓库根目录下使用 Python 3.10 或更高版本：

```sh
python -m pip install -e ".[dev,web]"
python examples/audit_paper_demos.py
```

以下示例采用独立的评价网格。F/8 单片与上文 Fig. 3 的 F/5.6 单片是不同设计。

## 演示案例

项目包含单片、Cooke 三片和四片 C-mount 案例。最终指标采用独立的 11 视场 × 9 波长审计和 96×32 确定性瞳面采样。

| 案例 | 系统规格 | 优化环带拓扑 | 均值 RMS / µm | 最差 RMS / µm | 最小通光率 |
|---|---|---|---:|---:|---:|
| [单片](configs/demo_cases/designs/singlet_final.yml) | EFL 100 mm · F/8 · ±1° | 后表面，M=30，**12 环** | 5.981 | 15.616 | 0.99580 |
| [Cooke 三片](configs/paper_demos/designs/triplet_postrefine_100.yml) | EFL 100 mm · F/2.8 · ±5° | 第二片前表面，M=90，**41 环** | 7.951 | 19.049 | 1.00000 |
| [四片 C-mount](configs/demo_cases/designs/four_element_final.yml) | EFL 28 mm · F/2 · ±15.88° | 第四片前表面，M=30，**19 环** | 3.390 | 8.834 | 0.98655 |

<details>
<summary>Cooke 三片优化动图与点列图</summary>

### 多片自动优化

公开示例优化 Cooke 三片镜头第二片的环带前表面。

![Cooke 三片镜头自动优化](docs/assets/multi_element_optimization.gif)

![优化后三视场点列图](docs/assets/multi_element_spot_diagram.png)

```powershell
python examples/run_multi_element.py
```

</details>

<details>
<summary>光学模型、优化器与 CODE V 验证</summary>

### 光学模型

每个环带采用局部面型：

$$
z_i(r)=\left(\frac{c}{2}+\Delta A_{1,i}\right)r^2+A_{2,i}r^4+\Delta Z_i,
\quad r\in(R_{i-1},R_i].
$$

设计波长 $\lambda_0$ 下，相邻环带满足完整系统光程分支：

$$
\bar L_{i+1}-\bar L_i=M\lambda_0.
$$

RayWave 直接累加瞳面复振幅：

$$
U(P)=\sum_j w_jK_j(P)e^{ikL_j(P)},\qquad \mathrm{PSF}(P)=|U(P)|^2.
$$

受约束 LM 在零空间 $N$ 中求可行步：

$$
\min_y\left\|r+J(\Delta x_p+Ny)\right\|_2^2+
\lambda\left\|D(\Delta x_p+Ny)\right\|_2^2,
\qquad A\Delta x_p=-c.
$$

### 一阶与二阶优化

五个相同近零功率种子、相同残差与拓扑、300 步：

| 方法 | 阶次 | 3×3 均值 RMS / µm | 99 节点均值 RMS / µm | 48 节点均值 RMS / µm | 48 节点最差 RMS / µm |
|---|---|---:|---:|---:|---:|
| Adam | 一阶 | 5.195 ± 0.070 | 3.821 ± 0.075 | 3.301 | 5.544 |
| LM | Gauss–Newton | 5.563 ± 0.096 | 4.260 ± 0.042 | 3.926 | 5.956 |

### CODE V–RayWave PSF 验证

CODE V FFT PSF 与 EADLD RayWave 使用相同处方、孔径、采样和像面网格。

![CODE V 与 RayWave PSF 验证](docs/assets/codev_raywave_psf.png)

| 波长 / nm | PSF NRMSE | CODE V Strehl | RayWave Strehl | Strehl 差值 |
|---:|---:|---:|---:|---:|
| 486.1 | 0.0350 | 0.07694 | 0.07690 | −0.00004 |
| 550.0 | 0.0337 | 0.20753 | 0.20655 | −0.00097 |
| 656.3 | 0.0179 | 0.04831 | 0.04929 | +0.00098 |

RayWave 检查：

```powershell
python -m eadld.main test -c configs/raywave_zonal/defaults.yml -c configs/raywave_zonal/designs/visible_f100_f2_m480.yml -c configs/raywave_zonal/wave.yml
```

</details>

<details>
<summary>其他项目：神经网络生成初始结构</summary>

### 初始结构生成

初始结构由带结构先验的轻量条件网络生成，随后直接进入 EADLD 真实光线追迹；生成后不再优化。
网络细节和权重不公开。

74 mm · F/2.8 · ±6.17° · 435–656 nm · 8 片

![网络生成初始结构](docs/assets/initial_structure_layout.png)

![网络生成初始结构点列图](docs/assets/initial_structure_spots.png)

平均/最差 RMS：9.97/12.09 µm；有效光线：100%。

</details>

EADLD（端到端自动衍射镜头设计）基于 [EISOPTX](https://light.princeton.edu/generalized-aberrations) 开发。参见 [MIT 许可](LICENSE)。
