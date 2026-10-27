# Gallery

Five pictures made by this recipe's `python3 -m mac generate` on one M5 Ultra from checkpoint
revision 85975793, at the card's defaults (50 steps, guidance 3, the empty negative prompt skipping block 22). Nothing was
picked or retouched: each is the one picture its prompt and seed gave.

They were made on the pinned engine, which decodes the latents on Metal. Decoded in torch instead (engine 772283b6,
the same latents), each differs from these by at most 1 in any 8-bit value (93.2 to 98.4 dB PSNR). Times are not given
here: the runs shared the Mac with other work. The recipe's measured speeds are in the [README](../../README.md).

| picture | size | seed |
|---|---|---|
| [1-bookshop.png](1-bookshop.png) | 1024 x 1024 | 42 |
| [2-portrait.png](2-portrait.png) | 1024 x 1024 | 7 |
| [3-sign.png](3-sign.png) | 1024 x 1024 | 42 |
| [4-fridge-zh.png](4-fridge-zh.png) | 1200 x 880 | 7 |
| [5-valley.png](5-valley.png) | 1344 x 768 | 3 |

`4-fridge-zh.png` is byte for byte the picture of the `fridge-zh-1200x880-7` check.

## Prompts

1. A cozy bookshop interior on a rainy evening, warm lamplight, a cat sleeping on a stack of old books, rain streaking
   the window
2. Close-up portrait of an elderly fisherman with a weathered face and a knitted wool cap, soft overcast light, shallow
   depth of field, photograph
3. A vintage enamel shop sign that reads "OPEN 24 HOURS" in bold red letters, mounted on a brick wall
4. The model card's prompt, [cases/fridge-zh.txt](../../cases/fridge-zh.txt)
5. A wide mountain valley at sunrise, mist over a winding river, pine forests, dramatic clouds, landscape photograph

![bookshop](1-bookshop.png)
![portrait](2-portrait.png)
![sign](3-sign.png)
![sticky note](4-fridge-zh.png)
![valley](5-valley.png)
