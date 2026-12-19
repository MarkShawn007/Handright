# Handright Unified 架构

入口共享一套排版和绘制逻辑。低层 `handwrite` 适合已有背景、分页模板和自定义 mapper；高层 `write` 处理纸张选择、字体发现、效果、缺字汇总和批量导出。

```text
Python write / write_files ← CLI · MCP stdio · Web loopback
  → api.py 校验、fontfinder.py 解析字体、paper.py 建纸
  → Template.resolve → _text → _layout → PageDraft
  → _render → _glyph + _marks → _ink → effects → Pillow 页面
  → WriteResult.save / io.save_images / io.save_pdf
Python handwrite → 同一 Template、布局和 Renderer → 图片迭代器或 PDF
```

## 输入、排版与随机性

- [模板](../handright/_template.py) 的字段表是默认值、校验、访问器和参数列表的共同来源。前 18 项为历史位置参数，扩展只接受关键字。`resolve()` 固化字体状态、字号、纸面、样式和个人偏好，避免把不可序列化的字体句柄交给子进程。
- [文字](../handright/_text.py) 处理空白、拉丁词组、中文标点和显式分页。[`_layout.py`](../handright/_layout.py) 计算可用行宽、行距、格子、换页、避头尾和书写状态，先检查插入错字后是否还能放下正确字符。字形按个人样本、主字体、回退字体查找。低层缺字产生 `MissingGlyphWarning`，高层请检查 `result.warnings` 和实际输出。
- [随机数](../handright/_rng.py) 将显式 seed 映射为稳定熵，再按用途派生 NumPy 随机流。习惯、布局、涂改和页级渲染分开。新增扰动关闭时不额外抽样。测试覆盖不同解释器、并行映射与全局随机状态隔离；不同 FreeType、字体和部分第三方效果可能改变像素。

## 从字形到页面

1. [字体](../handright/_fonts.py) 按字体状态、超采样和字形取缓存，拆成有透明度的连通区域。[`_analysis.py`](../handright/_analysis.py) 校准高度、笔画宽度、骨架和距离场。连通域是近似笔画，不等于真实书写轨迹。
2. [渲染器](../handright/_render.py) 给每字叠加大小、倾斜、部件局部变换和位移场。开启拉伸后，以墨迹权重计算主轴并以组件中心为支点缩放。随机半径使用各组件独立的蒙版，不修改共享字形。
3. [笔尖](../handright/_glyph.py) 用压力、边缘和骨架距离重描。已校准笔尖将统一字重加在最后的距离值上；原字形、个人笔迹或无法校准的字体保留轮廓处理。标点和划线使用 [程序化笔迹](../handright/_marks.py)。[`_ink.py`](../handright/_ink.py) 以覆盖率和墨深合成纸张，保留透明背景。最后按需应用 [扫描或手机效果](../handright/effects.py)。
4. [导出](../handright/io.py) 按扩展名或指定格式选择编码器，统一处理透明通道、DPI 和序号。PDF 逐页写入图像、页面对象和交叉引用表；文件先在同目录写入再用 `os.replace` 替换，内存接口返回定位到开头的流。PDF 是图片页面，无可搜索文字层。

## 个人笔迹与界面

[`hand/`](../handright/hand/) 的 `sheet` 与 `ingest` 管理采样纸和定位校正；`segment` 切分自由书写照片并支持人工检查边界；`profile` 保存样本及来源，`habits` 从已标注句子估计习惯，`synth` 用参考字体和拆分表组合未采集的字，`plan` 给出补采建议。合成失败时使用后备字体，来源可见 `result.settings["hand_sources"]`。使用有授权的笔迹，原始图片和档案放在版本控制之外。

[`cli.py`](../handright/cli.py) 的 `--set`、[`mcp_server.py`](../handright/mcp_server.py) 的 `template` 均传入 API 参数校验；查看 `handright schema` 获取清单。[`gui/server.py`](../handright/gui/server.py) 提供回环 HTTP 界面和预览、PDF、ZIP，限制单次渲染规模并检查 Host/Origin。渲染无需上传文本；显式下载字体和查询远端是独立操作。

相关约束：[渲染规格](dev/realism-spec.md)、[迁移指南](migration-9.md)、[测试报告](TEST_REPORT.md)。
