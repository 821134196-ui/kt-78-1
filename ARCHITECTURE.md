# 电路仿真求解器（SPICE子集）架构设计

## 项目概述

本项目实现了一个简化版的SPICE电路仿真器，用于电路教学与设计验证。支持直流分析（DC）、交流分析（AC）和瞬态分析（Tran）。

## 目录结构

```
spice_simulator/
├── __init__.py              # 模块入口
├── circuit.py               # 电路核心类（节点管理、MNA矩阵组装）
├── parser.py                # SPICE网表解析器
├── diagnostics.py           # 电路诊断模块
├── visualization.py         # 结果可视化与数据导出
├── core/                    # 核心数据结构
│   ├── __init__.py
│   ├── types.py             # 类型定义（Node、Stamp、结果类）
│   └── matrix.py            # 矩阵工具与异常定义
├── elements/                # 元件模型库
│   ├── __init__.py
│   ├── base.py              # 元件基类（Element stamp接口）
│   ├── resistor.py          # 电阻
│   ├── capacitor.py         # 电容
│   ├── inductor.py          # 电感
│   ├── sources.py           # 独立源与受控源
│   └── diode.py             # 二极管
├── solvers/                 # 求解器
│   ├── __init__.py
│   ├── linear.py            # 线性方程组求解
│   └── nonlinear.py         # 非线性求解（牛顿-拉夫逊）
└── analysis/                # 分析类型
    ├── __init__.py
    ├── dc.py                # 直流分析
    ├── ac.py                # 交流分析
    └── tran.py              # 瞬态分析
```

## 核心模块设计

### 1. 元件Stamp接口设计

所有元件都继承自 `Element` 基类，实现统一的stamp接口：

```python
class Element(ABC):
    # 返回元件连接的节点数
    def get_num_nodes(self) -> int: ...

    # 是否需要额外的行（如电压源、电感）
    def needs_extra_row(self) -> bool: ...

    # DC分析时的stamp操作
    def stamp_dc(self, node_map, x) -> Stamp: ...

    # AC分析时的stamp操作
    def stamp_ac(self, node_map, freq, op_voltages) -> Stamp: ...

    # 瞬态分析时的stamp操作
    def stamp_tran(self, node_map, dt, method, prev_x, prev_state) -> Tuple[Stamp, Dict]: ...
```

**Stamp数据结构:**
- `rows`: 矩阵行索引列表
- `cols`: 矩阵列索引列表
- `values`: 矩阵值列表
- `rhs_rows`: 右端向量行索引
- `rhs_values`: 右端向量值

### 2. MNA矩阵组装流程

1. **节点编号**: 电路类为每个非接地节点分配唯一索引
2. **额外行分配**: 为电压源、电感等元件分配额外的行（用于电流变量）
3. **元件Stamp**: 遍历所有元件，调用其 `stamp_*` 方法获取stamp
4. **矩阵填充**: 将所有元件的stamp累加到MNA矩阵和RHS向量

### 3. 新增元件模型扩展点

要添加新的元件类型，需要：

1. 在 `spice_simulator/elements/` 下创建新文件
2. 继承适当的基类（LinearElement/NonlinearElement/DynamicElement）
3. 实现抽象方法
4. 在 `ELEMENT_MAP` 中注册

**示例：添加MOSFET元件**

```python
# elements/mosfet.py
@dataclass
class MOSFET(NonlinearElement):
    def get_num_nodes(self) -> int:
        return 4  # D, G, S, B

    def stamp_dc(self, node_map, x) -> Stamp:
        # 实现非线性stamp
        pass

    def stamp_ac(self, node_map, freq, op_voltages) -> Stamp:
        # 小信号线性化stamp
        pass

    def stamp_tran(self, node_map, dt, method, prev_x, prev_state) -> Tuple[Stamp, Dict]:
        # 瞬态分析stamp（含寄生电容）
        pass
```

在 `elements/__init__.py` 中注册：
```python
ELEMENT_MAP = {
    ...
    'M': MOSFET,  # M开头表示MOSFET
}
```

## 关键算法说明

### 1. 非线性收敛（牛顿-拉夫逊迭代）

**算法流程:**
```
初始化 x0 = 0
for iter = 1 to max_iter:
    组装雅可比矩阵 J 和残差向量 f(x)
    求解 J·Δx = -f(x)
    更新 x_new = x + Δx
    检查收敛: ||Δx|| < tol 或 ||Δx|| / ||x_new|| < rel_tol
    若收敛，break
    若发散，使用阻尼更新（减小步长）
```

**收敛控制参数:**
- `tol`: 绝对误差容限（默认 1e-6）
- `rel_tol`: 相对误差容限（默认 1e-6）
- `max_iter`: 最大迭代次数（默认 100）

### 2. 瞬态分析步长控制

**积分方法:**
- **后向欧拉 (Backward Euler)**: 一阶隐式，无条件稳定
  ```
  x_{n+1} = x_n + dt·f(x_{n+1})
  ```
- **梯形法 (Trapezoidal)**: 二阶隐式，无条件稳定
  ```
  x_{n+1} = x_n + 0.5·dt·(f(x_n) + f(x_{n+1}))
  ```

**自适应步长策略:**
```
计算 x_new 和 x_old 的相对变化
如果 变化 > 0.5:
    dt = dt / 2  # 减小步长，重试
否则如果 变化 < 0.01:
    dt = min(dt * 2, dt_max)  # 增大步长
否则如果 变化 > 0.1:
    dt = max(dt / 2, dt_min)  # 适度减小
```

### 3. 小信号AC分析

**流程:**
1. 先执行DC分析，求得工作点
2. 在工作点处对非线性元件线性化
3. 对每个频率点，用复阻抗（s=jω）替代动态元件
4. 求解复线性方程组

## 诊断功能

- **奇异矩阵检测**: 计算矩阵条件数，检测是否存在浮空节点
- **不收敛提示**: 记录迭代过程，分析发散原因
- **浮空节点检测**: 检查节点连接的元件数量和类型
- **电压环检测**: 检查是否存在纯电压源构成的环路
- **电流割集检测**: 检查电流源是否有并联导电路径

## 使用示例

```python
from spice_simulator import Circuit, DCAnalysis, TranAnalysis
from spice_simulator.diagnostics import CircuitDiagnostics
from spice_simulator.visualization import plot_tran

# 从网表构建电路
circuit = Circuit()
circuit.build_from_netlist("""
* RC电路
V1 1 0 SIN(0 5 60)
R1 1 2 1k
C1 2 0 10u
.end
""")

# 诊断检查
diag = CircuitDiagnostics(circuit)
print(diag.get_diagnostic_report())

# 瞬态分析
tran = TranAnalysis(circuit)
result = tran.run(0, 50e-3, 100e-6, method='trapezoidal')

# 可视化
fig = plot_tran(result, nodes=['1', '2'])
fig.savefig('waveform.png')
```
