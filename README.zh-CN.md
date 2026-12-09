# 每日圣诞代码 🎄

用代码画出来的圣诞场景：Python + NumPy + Pillow，没有游戏引擎。完整源码。

[English](README.md) · **简体中文**

<p align="center">
<img src="assets/christmas_tree.gif" width="13%" alt="雪夜旋转圣诞树">
<img src="assets/particle_tree.gif" width="13%" alt="极光粒子圣诞树">
<img src="assets/silver_tree.gif" width="13%" alt="银色光带圣诞树">
<img src="assets/bokeh_tree.gif" width="13%" alt="虚焦对焦圣诞树">
<img src="assets/teal_tree.gif" width="13%" alt="粒子聚拢圣诞树">
<img src="assets/blue_tree.gif" width="13%" alt="Spiral Light Tree">
</p>

> **目前已开源 6 款，圣诞期间陆续更新。**
> ⭐ 点个 Star，再点 👀 Watch → Custom → Releases，下一款上线你会第一时间收到通知。

## 效果列表

| # | 效果 | 运行 | 视频 |
|---|---|---|---|
| 1 | **雪夜旋转圣诞树**<br>慢慢旋转的立体松树，闪灯、光带、飘雪，画面里滚动着它自己的源码。 | `python3 christmas_tree.py --tiktok --video tree.mp4` | [抖音](https://www.douyin.com/video/7715407112843421882) |
| 2 | **极光粒子圣诞树**<br>极光夜空下，漂浮的粒子聚成一棵圣诞树，挂上装饰，放起烟花，写出贺词。 | `python3 particle_tree.py` | [TikTok](https://www.tiktok.com/@vyrafx.studio/video/7716203644344978706) |
| 3 | **银色光带圣诞树**<br>烟花炸开，光带盘旋、收拢，长成一棵银色的树，最后以一场光雨收尾。 | `python3 silver_tree.py` | [抖音](https://www.douyin.com/video/7716205764264609649) |
| 4 | **虚焦对焦圣诞树**<br>虚焦的光圈慢慢对上焦，聚成一棵圣诞树，树顶的星星也是粒子拼的。 | `python3 bokeh_tree.py` | [TikTok](https://www.tiktok.com/@vyrafx.studio/video/7716419335622872328) · [抖音](https://www.douyin.com/video/7716429200090391291) |
| 5 | **粒子聚拢圣诞树**<br>四面八方的光点被吸过来，聚成一棵锯齿枝条的树，最后又散回原来的光点云里。12 秒无缝循环。 | `python3 teal_tree.py` | [TikTok](https://www.tiktok.com/@vyrafx.studio/video/7716959438115998983) · [抖音](https://www.douyin.com/video/7716957964498454715) |
| 6 | **Spiral Light Tree**<br>两条光带从树尖螺旋画下来，成树后星星、挂饰和烟花依次出现；结尾树暗成一层淡影，被下一轮重新画亮。15 秒无缝循环。 | `python3 blue_tree.py` | [抖音](https://www.douyin.com/video/7717313394026775525) |

## 怎么运行

```bash
git clone https://github.com/uenoaya/daily-christmas-code.git
cd daily-christmas-code
pip install -r requirements.txt
python3 particle_tree.py
```

- 在 Python 3.11 上测试过。导出视频需要 [ffmpeg](https://ffmpeg.org/)（`brew install ffmpeg` 或 `apt install ffmpeg`）。
- 每个效果都能只导出一张静帧：`python3 particle_tree.py --shot tree.png --time 8`。
- 用 `--text "新年快乐"` 换成你自己的贺词。
- `christmas_tree.py` 还有实时窗口（需要 `pygame-ce`）和网页模式（`--web`）。
- 仓库不带字体。macOS 会用系统自带字体，其他系统回退到 DejaVu 或 Pillow 默认字体，所以 Linux、Windows 上贺词请用英文，中文可能显示成方块。

## 找到我

抖音：uenoaya · [TikTok @vyrafx.studio](https://www.tiktok.com/@vyrafx.studio) · GitHub：[@uenoaya](https://github.com/uenoaya)

用这份代码做了自己的版本？发出来并 @ 我 围观吧！

## 许可

[MIT](LICENSE)。随便用、随便改，也可以拿去发视频。署名欢迎，不强求。
