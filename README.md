# Daily Christmas Code 🎄

Christmas scenes drawn entirely in code. Python, NumPy and Pillow, no game engine. Full source included.

**English** · [简体中文](README.zh-CN.md)

<p align="center">
<img src="assets/christmas_tree.gif" width="13%" alt="Snowy Night Tree">
<img src="assets/particle_tree.gif" width="13%" alt="Aurora Particle Tree">
<img src="assets/silver_tree.gif" width="13%" alt="Silver Ribbon Tree">
<img src="assets/bokeh_tree.gif" width="13%" alt="Bokeh Focus Tree">
<img src="assets/teal_tree.gif" width="13%" alt="Particle Gathering Tree">
<img src="assets/blue_tree.gif" width="13%" alt="Spiral Light Tree">
</p>

> **6 effects so far, and more on the way through the holidays.**
> ⭐ Star this repo, then 👀 Watch → Custom → Releases, and you won't miss the next one.

## Effects

| # | Effect | Run | Video |
|---|---|---|---|
| 1 | **Snowy Night Tree**<br>A slowly turning 3D pine with twinkling lights, light ribbons and falling snow. Its own source code scrolls past. | `python3 christmas_tree.py --tiktok --video tree.mp4` | [Douyin](https://www.douyin.com/video/7715407112843421882) |
| 2 | **Aurora Particle Tree**<br>A tree grown from drifting particles under a northern-lights sky, with ornaments, fireworks and a greeting. | `python3 particle_tree.py` | [TikTok](https://www.tiktok.com/@vyrafx.studio/video/7716203644344978706) |
| 3 | **Silver Ribbon Tree**<br>Fireworks burst, ribbons of light spiral in and gather into a tree, then a finale of light. | `python3 silver_tree.py` | [Douyin](https://www.douyin.com/video/7716205764264609649) |
| 4 | **Bokeh Focus Tree**<br>Out-of-focus lights drift into focus and settle into a tree, crowned by a star made of particles. | `python3 bokeh_tree.py` | [TikTok](https://www.tiktok.com/@vyrafx.studio/video/7716419335622872328) · [Douyin](https://www.douyin.com/video/7716429200090391291) |
| 5 | **Particle Gathering Tree**<br>Lights drift in from every side and gather into a tree of zigzag branches, then scatter back into the cloud they came from. A seamless 12-second loop. | `python3 teal_tree.py` | [TikTok](https://www.tiktok.com/@vyrafx.studio/video/7716959438115998983) · [Douyin](https://www.douyin.com/video/7716957964498454715) |
| 6 | **Spiral Light Tree**<br>Two ribbons of light spiral down from the tip and draw the tree, then the star, ornaments and fireworks arrive. At the end the tree dims into a ghost that the next loop redraws. A seamless 15-second loop. | `python3 blue_tree.py` | [Douyin](https://www.douyin.com/video/7717313394026775525) |

## Run it

```bash
git clone https://github.com/uenoaya/daily-christmas-code.git
cd daily-christmas-code
pip install -r requirements.txt
python3 particle_tree.py
```

- Tested on Python 3.11. Video export needs [ffmpeg](https://ffmpeg.org/) (`brew install ffmpeg` or `apt install ffmpeg`).
- Every effect can render a single still: `python3 particle_tree.py --shot tree.png --time 8`.
- Change the greeting with `--text "Happy Holidays"`.
- `christmas_tree.py` also has a live window (needs `pygame-ce`) and a web page mode (`--web`).
- Fonts are not bundled. macOS system fonts are used when present, otherwise DejaVu or Pillow's default. On Linux and Windows, keep greetings in English; Chinese text may render as boxes.

## Find me

[TikTok @vyrafx.studio](https://www.tiktok.com/@vyrafx.studio) · Douyin: uenoaya · GitHub: [@uenoaya](https://github.com/uenoaya)

Made something with this code? Post it and tag me, I'd love to see it.

## License

[MIT](LICENSE). Use it, remix it, post videos made with it. A mention is appreciated but not required.
