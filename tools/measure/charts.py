#!/usr/bin/env python3
# charts.py : draws the README's two charts, each for a light and a dark page, into
#   docs/images/, and prints the sentences the README says of them, from the same figures.
#   The figures are those of docs/tested.md, "Against Ollama on rented cards": waves 5, 5b and
#   5c (22 and 23 November 2026), recomputed from each host's logs. Change them here when they
#   change there, then run from the repository's root:
#   python3 tools/measure/charts.py
from pathlib import Path
from statistics import median

# llama3.2:1b on a card that has worked for 45 s, tokens a second in total with one and with
# four requests: (card, wave, one, four). One host of each card, the newest wave that measured
# it, the mean of its two rounds. scallama's own figures: they stand whatever Ollama did there.
CARDS = [
    ("Quadro P2000", "5b", 77.0, 186.4),
    ("GTX 1660", "5c", 110.8, 409.0),
    ("GTX 1650", "5c", 113.3, 277.9),
    ("Quadro P4000", "5", 115.0, 250.2),
    ("GTX 1070", "5b", 127.9, 328.8),
    ("Tesla T4", "5c", 138.1, 383.6),
    ("GTX 1660 Super", "5", 141.8, 393.1),
    ("RTX A2000", "5c", 167.6, 550.0),
    ("RTX 2060", "5", 169.1, 590.0),
    ("RTX 4060", "5b", 169.7, 620.0),
    ("RTX 3060 Ti", "5", 171.0, 616.0),
    ("L4", "5b", 172.6, 568.2),
    ("Tesla P100", "5", 178.7, 546.7),
    ("RTX 4060 Ti", "5", 178.8, 647.0),
    ("GTX 1080 Ti", "5", 190.8, 544.0),
    ("RTX 2060 Super", "5", 211.8, 585.9),
    ("RTX 3060", "5b", 218.9, 732.7),
    ("RTX A4000", "5b", 219.4, 726.7),
    ("RTX 2070", "5b", 220.6, 615.7),
    ("RTX 3070", "5", 241.1, 656.7),
    ("RTX 2080 Ti", "5b", 243.8, 710.3),
    ("RTX 5060", "5b", 255.7, 903.4),
    ("RTX 5060 Ti", "5b", 265.9, 919.2),
    ("A10", "5", 283.4, 829.7),
    ("RTX 4070", "5b", 297.6, 1011.8),
    ("TITAN RTX", "5", 314.2, 966.2),
    ("Tesla V100", "5b", 336.7, 984.6),
    ("RTX A5000", "5c", 379.9, 1085.6),
    ("RTX 5070", "5", 386.5, 1350.9),
    ("RTX 3080 Ti", "5c", 400.7, 1226.1),
    ("RTX 3080", "5c", 407.8, 1310.9),
    ("RTX 4080", "5c", 409.5, 1454.8),
    ("RTX 3090", "5", 454.4, 1427.6),
    ("RTX 5070 Ti", "5b", 501.1, 1804.5),
    ("RTX 5080", "5c", 504.5, 1744.8),
    ("RTX 4090", "5b", 544.6, 1893.6),
    ("RTX 5090", "5", 799.3, 2777.6),
]
# Against Ollama on the same host the same hour: (host, model, requests, scallama's two
# rounds, Ollama's two rounds). Only the rows where Ollama's threads were within the host's
# processor quota (docs/tested.md says which, and lists the rows that are not a comparison).
AGAINST = [
    ("GTX 1070", "llama3.2:1b", 1, (127.8, 128.1), (115.4, 115.3)),
    ("GTX 1070", "llama3.2:1b", 2, (210.8, 210.3), (228.7, 230.1)),
    ("GTX 1070", "llama3.2:1b", 4, (328.8, 328.8), (370.1, 377.0)),
    ("GTX 1070", "gemma3:4b", 1, (53.8, 53.8), (47.9, 47.9)),
    ("GTX 1070", "gemma3:4b", 2, (94.0, 93.5), (89.9, 90.1)),
    ("GTX 1070", "gemma3:4b", 4, (146.0, 146.2), (124.9, 125.7)),
    ("GTX 1650", "llama3.2:1b", 1, (113.3, 113.3), (99.1, 102.4)),
    ("GTX 1650", "llama3.2:1b", 2, (206.7, 205.8), (174.3, 171.9)),
    ("GTX 1650", "llama3.2:1b", 4, (277.5, 278.3), (240.1, 254.9)),
    ("GTX 1660", "llama3.2:1b", 1, (110.7, 111.0), (108.6, 109.0)),
    ("GTX 1660", "llama3.2:1b", 2, (218.7, 218.0), (197.7, 198.7)),
    ("GTX 1660", "llama3.2:1b", 4, (409.7, 408.4), (345.7, 348.5)),
    ("GTX 1660", "gemma3:4b", 1, (55.9, 56.2), (53.2, 53.1)),
    ("GTX 1660", "gemma3:4b", 2, (99.4, 100.8), (94.2, 94.2)),
    ("GTX 1660", "gemma3:4b", 4, (141.3, 145.0), (138.5, 139.5)),
    ("L4", "llama3.2:1b", 1, (172.8, 172.4), (162.0, 162.6)),
    ("L4", "llama3.2:1b", 2, (325.0, 323.0), (291.8, 291.7)),
    ("L4", "llama3.2:1b", 4, (564.4, 572.1), (529.5, 529.5)),
    ("L4", "gemma3:4b", 1, (82.0, 82.0), (79.9, 79.5)),
    ("L4", "gemma3:4b", 2, (143.9, 144.5), (144.8, 145.2)),
    ("L4", "gemma3:4b", 4, (247.6, 249.3), (238.4, 241.7)),
    ("L4", "qwen3:14b", 1, (25.8, 25.2), (26.5, 26.3)),
    ("L4", "qwen3:14b", 2, (47.4, 47.4), (49.3, 48.7)),
    ("L4", "qwen3:14b", 4, (82.7, 82.6), (66.3, 65.3)),
    ("Quadro P2000", "llama3.2:1b", 1, (77.0, 76.9), (67.3, 66.9)),
    ("Quadro P2000", "llama3.2:1b", 2, (127.5, 127.0), (138.5, 138.4)),
    ("Quadro P2000", "llama3.2:1b", 4, (186.1, 186.7), (217.6, 216.2)),
    ("RTX 2070", "llama3.2:1b", 1, (220.8, 220.4), (203.0, 202.3)),
    ("RTX 2070", "llama3.2:1b", 2, (395.1, 394.5), (353.8, 353.9)),
    ("RTX 2070", "llama3.2:1b", 4, (614.6, 616.8), (521.3, 520.6)),
    ("RTX 2070", "gemma3:4b", 1, (88.8, 89.0), (88.0, 87.7)),
    ("RTX 2070", "gemma3:4b", 2, (162.2, 160.9), (145.5, 145.7)),
    ("RTX 2070", "gemma3:4b", 4, (213.9, 214.5), (192.7, 192.3)),
    ("RTX 2080 Ti", "llama3.2:1b", 1, (243.8, 243.7), (230.5, 230.9)),
    ("RTX 2080 Ti", "llama3.2:1b", 2, (411.9, 414.4), (374.7, 375.8)),
    ("RTX 2080 Ti", "llama3.2:1b", 4, (714.4, 706.3), (563.3, 562.5)),
    ("RTX 2080 Ti", "gemma3:4b", 1, (100.7, 99.8), (100.7, 100.6)),
    ("RTX 2080 Ti", "gemma3:4b", 2, (171.2, 171.6), (163.8, 162.3)),
    ("RTX 2080 Ti", "gemma3:4b", 4, (235.3, 236.4), (221.1, 221.1)),
    ("RTX 2080 Ti", "qwen3:14b", 1, (46.7, 46.7), (46.3, 46.3)),
    ("RTX 2080 Ti", "qwen3:14b", 2, (86.0, 86.1), (77.5, 77.9)),
    ("RTX 2080 Ti", "qwen3:14b", 4, (112.7, 112.5), (105.2, 105.3)),
    ("RTX 3060", "llama3.2:1b", 1, (219.0, 218.8), (208.9, 208.9)),
    ("RTX 3060", "llama3.2:1b", 2, (408.1, 408.0), (387.4, 387.0)),
    ("RTX 3060", "llama3.2:1b", 4, (732.2, 733.2), (685.8, 655.0)),
    ("RTX 3060", "gemma3:4b", 1, (101.7, 101.6), (96.3, 96.2)),
    ("RTX 3060", "gemma3:4b", 2, (183.8, 184.2), (178.3, 177.7)),
    ("RTX 3060", "gemma3:4b", 4, (301.2, 301.9), (252.6, 252.9)),
    ("RTX 3060", "qwen3:14b", 1, (34.0, 34.0), (34.6, 34.6)),
    ("RTX 3060", "qwen3:14b", 2, (64.1, 64.1), (67.0, 67.0)),
    ("RTX 3060", "qwen3:14b", 4, (108.1, 110.2), (92.9, 92.8)),
    ("RTX 3080", "llama3.2:1b", 1, (407.8, 407.7), (364.0, 363.9)),
    ("RTX 3080", "llama3.2:1b", 2, (747.6, 751.2), (635.7, 636.0)),
    ("RTX 3080", "llama3.2:1b", 4, (1307.8, 1314.1), (1071.2, 1067.8)),
    ("RTX 3080", "gemma3:4b", 1, (177.5, 177.2), (166.2, 165.7)),
    ("RTX 3080", "gemma3:4b", 2, (303.0, 303.9), (295.6, 294.7)),
    ("RTX 3080", "gemma3:4b", 4, (489.2, 487.2), (440.5, 438.3)),
    ("RTX 3080 Ti", "llama3.2:1b", 1, (401.4, 400.0), (390.5, 389.3)),
    ("RTX 3080 Ti", "llama3.2:1b", 2, (797.2, 796.7), (681.7, 683.0)),
    ("RTX 3080 Ti", "llama3.2:1b", 4, (1228.2, 1224.0), (1142.2, 1141.1)),
    ("RTX 3080 Ti", "gemma3:4b", 1, (183.2, 183.1), (166.9, 166.9)),
    ("RTX 3080 Ti", "gemma3:4b", 2, (311.6, 313.4), (296.0, 297.1)),
    ("RTX 3080 Ti", "gemma3:4b", 4, (534.8, 529.9), (422.7, 421.8)),
    ("RTX 3080 Ti", "qwen3:14b", 1, (55.4, 55.4), (53.2, 52.9)),
    ("RTX 3080 Ti", "qwen3:14b", 2, (92.8, 92.3), (94.6, 94.7)),
    ("RTX 3080 Ti", "qwen3:14b", 4, (196.7, 196.2), (132.4, 132.6)),
    ("RTX 4060", "llama3.2:1b", 1, (169.9, 169.5), (159.5, 160.4)),
    ("RTX 4060", "llama3.2:1b", 2, (330.5, 328.0), (287.8, 287.8)),
    ("RTX 4060", "llama3.2:1b", 4, (620.7, 619.2), (491.1, 492.9)),
    ("RTX 4060", "gemma3:4b", 1, (81.4, 81.8), (79.3, 79.4)),
    ("RTX 4060", "gemma3:4b", 2, (151.3, 149.8), (145.2, 146.1)),
    ("RTX 4060", "gemma3:4b", 4, (256.4, 254.8), (226.9, 232.0)),
    ("RTX 4070", "llama3.2:1b", 1, (297.8, 297.5), (259.0, 260.6)),
    ("RTX 4070", "llama3.2:1b", 2, (551.6, 555.0), (464.8, 397.5)),
    ("RTX 4070", "llama3.2:1b", 4, (1014.2, 1009.3), (655.1, 698.4)),
    ("RTX 4070", "gemma3:4b", 1, (141.8, 141.4), (124.6, 132.2)),
    ("RTX 4070", "gemma3:4b", 2, (252.2, 252.0), (220.9, 223.9)),
    ("RTX 4070", "gemma3:4b", 4, (419.6, 411.3), (370.4, 367.4)),
    ("RTX 4070", "qwen3:14b", 1, (49.4, 49.3), (49.2, 48.8)),
    ("RTX 4070", "qwen3:14b", 2, (93.3, 93.4), (91.4, 90.4)),
    ("RTX 4070", "qwen3:14b", 4, (172.0, 172.4), (165.4, 165.1)),
    ("RTX 4080", "llama3.2:1b", 1, (409.6, 409.3), (379.2, 378.5)),
    ("RTX 4080", "llama3.2:1b", 2, (792.2, 793.4), (680.9, 679.4)),
    ("RTX 4080", "llama3.2:1b", 4, (1457.8, 1451.7), (1197.1, 1181.8)),
    ("RTX 4080", "gemma3:4b", 1, (188.7, 189.2), (184.0, 183.9)),
    ("RTX 4080", "gemma3:4b", 2, (342.5, 344.6), (333.6, 334.5)),
    ("RTX 4080", "gemma3:4b", 4, (567.1, 560.0), (565.7, 571.6)),
    ("RTX 4080", "qwen3:14b", 1, (67.6, 67.6), (67.9, 67.9)),
    ("RTX 4080", "qwen3:14b", 2, (131.9, 131.9), (129.3, 129.4)),
    ("RTX 4080", "qwen3:14b", 4, (238.7, 238.8), (245.8, 246.0)),
    ("RTX 4090", "llama3.2:1b", 1, (544.4, 544.8), (487.1, 485.2)),
    ("RTX 4090", "llama3.2:1b", 2, (1055.0, 1044.2), (843.4, 840.3)),
    ("RTX 4090", "llama3.2:1b", 4, (1900.7, 1886.5), (1459.6, 1434.6)),
    ("RTX 4090", "gemma3:4b", 1, (240.5, 240.7), (230.0, 227.0)),
    ("RTX 4090", "gemma3:4b", 2, (437.2, 434.8), (409.8, 413.0)),
    ("RTX 4090", "gemma3:4b", 4, (701.9, 705.0), (674.2, 663.6)),
    ("RTX 4090", "qwen3:14b", 1, (92.6, 92.5), (92.3, 92.4)),
    ("RTX 4090", "qwen3:14b", 2, (180.0, 180.0), (172.5, 171.1)),
    ("RTX 4090", "qwen3:14b", 4, (330.9, 329.7), (322.4, 321.2)),
    ("RTX 5060", "llama3.2:1b", 1, (257.4, 254.0), (217.5, 214.9)),
    ("RTX 5060", "llama3.2:1b", 2, (490.8, 483.9), (347.3, 346.8)),
    ("RTX 5060", "llama3.2:1b", 4, (912.9, 893.9), (531.8, 540.5)),
    ("RTX 5060", "gemma3:4b", 1, (114.8, 116.7), (102.3, 102.7)),
    ("RTX 5060", "gemma3:4b", 2, (198.5, 193.4), (177.2, 176.6)),
    ("RTX 5060", "gemma3:4b", 4, (225.3, 224.6), (249.2, 249.1)),
    ("RTX 5060 Ti", "llama3.2:1b", 1, (265.2, 266.6), (248.4, 246.7)),
    ("RTX 5060 Ti", "llama3.2:1b", 2, (499.9, 505.7), (444.0, 445.2)),
    ("RTX 5060 Ti", "llama3.2:1b", 4, (912.1, 926.3), (732.5, 772.1)),
    ("RTX 5060 Ti", "gemma3:4b", 1, (124.2, 125.0), (116.6, 115.6)),
    ("RTX 5060 Ti", "gemma3:4b", 2, (215.3, 210.6), (214.0, 210.7)),
    ("RTX 5060 Ti", "gemma3:4b", 4, (306.8, 307.8), (302.5, 301.1)),
    ("RTX 5060 Ti", "qwen3:14b", 1, (43.6, 43.4), (43.4, 43.6)),
    ("RTX 5060 Ti", "qwen3:14b", 2, (82.4, 82.6), (83.6, 83.4)),
    ("RTX 5060 Ti", "qwen3:14b", 4, (134.8, 134.4), (141.6, 140.7)),
    ("RTX 5070 Ti", "llama3.2:1b", 1, (501.2, 501.1), (480.8, 483.9)),
    ("RTX 5070 Ti", "llama3.2:1b", 2, (967.0, 966.7), (878.4, 879.7)),
    ("RTX 5070 Ti", "llama3.2:1b", 4, (1804.1, 1804.9), (1572.4, 1578.0)),
    ("RTX 5070 Ti", "gemma3:4b", 1, (224.7, 224.6), (217.9, 216.9)),
    ("RTX 5070 Ti", "gemma3:4b", 2, (396.6, 402.1), (404.9, 405.1)),
    ("RTX 5070 Ti", "gemma3:4b", 4, (644.5, 640.4), (660.9, 660.8)),
    ("RTX 5070 Ti", "qwen3:14b", 1, (78.5, 78.5), (83.1, 83.1)),
    ("RTX 5070 Ti", "qwen3:14b", 2, (155.9, 155.9), (157.1, 157.1)),
    ("RTX 5070 Ti", "qwen3:14b", 4, (257.5, 256.8), (266.0, 266.4)),
    ("RTX 5080 (Utah)", "llama3.2:1b", 1, (523.4, 523.9), (492.6, 494.6)),
    ("RTX 5080 (Utah)", "llama3.2:1b", 2, (1018.4, 1020.8), (872.4, 869.1)),
    ("RTX 5080 (Utah)", "llama3.2:1b", 4, (1868.1, 1868.7), (1499.1, 1503.5)),
    ("RTX 5080 (Utah)", "gemma3:4b", 1, (232.8, 233.0), (223.5, 224.4)),
    ("RTX 5080 (Utah)", "gemma3:4b", 2, (412.6, 413.0), (411.3, 412.6)),
    ("RTX 5080 (Utah)", "gemma3:4b", 4, (671.9, 662.0), (669.9, 657.0)),
    ("RTX 5080 (Utah)", "qwen3:14b", 1, (88.0, 87.9), (89.8, 90.1)),
    ("RTX 5080 (Utah)", "qwen3:14b", 2, (169.1, 169.9), (167.9, 167.8)),
    ("RTX 5080 (Utah)", "qwen3:14b", 4, (301.2, 302.3), (304.7, 304.5)),
    ("RTX 5080 (Florida)", "llama3.2:1b", 1, (504.6, 504.3), (476.3, 479.2)),
    ("RTX 5080 (Florida)", "llama3.2:1b", 2, (975.2, 978.1), (839.8, 819.6)),
    ("RTX 5080 (Florida)", "llama3.2:1b", 4, (1732.1, 1757.6), (1457.8, 1441.8)),
    ("RTX 5080 (Florida)", "gemma3:4b", 1, (221.3, 221.8), (214.9, 215.1)),
    ("RTX 5080 (Florida)", "gemma3:4b", 2, (380.5, 380.6), (397.3, 394.3)),
    ("RTX 5080 (Florida)", "gemma3:4b", 4, (598.9, 597.0), (619.0, 615.3)),
    ("RTX 5080 (Florida)", "qwen3:14b", 1, (86.2, 86.1), (88.5, 88.4)),
    ("RTX 5080 (Florida)", "qwen3:14b", 2, (165.0, 165.8), (164.7, 164.6)),
    ("RTX 5080 (Florida)", "qwen3:14b", 4, (279.3, 278.2), (285.8, 286.3)),
    ("RTX A2000", "llama3.2:1b", 1, (167.9, 167.2), (155.3, 154.0)),
    ("RTX A2000", "llama3.2:1b", 2, (313.5, 312.5), (293.8, 290.6)),
    ("RTX A2000", "llama3.2:1b", 4, (550.7, 549.3), (462.5, 465.1)),
    ("RTX A2000", "gemma3:4b", 1, (76.3, 76.3), (65.9, 65.4)),
    ("RTX A2000", "gemma3:4b", 2, (120.9, 121.0), (118.2, 118.1)),
    ("RTX A2000", "gemma3:4b", 4, (231.6, 233.1), (157.5, 156.5)),
    ("RTX A4000", "llama3.2:1b", 1, (219.5, 219.3), (207.5, 207.6)),
    ("RTX A4000", "llama3.2:1b", 2, (412.5, 410.2), (363.9, 362.7)),
    ("RTX A4000", "llama3.2:1b", 4, (730.6, 722.8), (621.9, 635.8)),
    ("RTX A4000", "gemma3:4b", 1, (96.1, 95.8), (96.7, 96.0)),
    ("RTX A4000", "gemma3:4b", 2, (170.2, 170.9), (176.3, 177.6)),
    ("RTX A4000", "gemma3:4b", 4, (284.4, 286.3), (266.8, 269.5)),
    ("RTX A4000", "qwen3:14b", 1, (34.0, 33.3), (35.1, 34.9)),
    ("RTX A4000", "qwen3:14b", 2, (60.9, 61.1), (65.2, 65.7)),
    ("RTX A4000", "qwen3:14b", 4, (106.2, 106.2), (87.6, 83.0)),
    ("RTX A5000", "llama3.2:1b", 1, (380.4, 379.5), (326.7, 327.4)),
    ("RTX A5000", "llama3.2:1b", 2, (696.5, 700.3), (566.5, 565.3)),
    ("RTX A5000", "llama3.2:1b", 4, (1086.5, 1084.7), (916.0, 916.6)),
    ("RTX A5000", "gemma3:4b", 1, (159.3, 159.2), (141.3, 140.3)),
    ("RTX A5000", "gemma3:4b", 2, (263.7, 265.8), (244.9, 244.3)),
    ("RTX A5000", "gemma3:4b", 4, (449.4, 453.1), (338.4, 339.2)),
    ("RTX A5000", "qwen3:14b", 1, (59.0, 58.9), (54.1, 53.0)),
    ("RTX A5000", "qwen3:14b", 2, (91.8, 92.0), (94.4, 94.6)),
    ("RTX A5000", "qwen3:14b", 4, (178.5, 178.8), (127.9, 127.5)),
    ("Tesla T4", "llama3.2:1b", 1, (137.0, 139.2), (132.5, 129.8)),
    ("Tesla T4", "llama3.2:1b", 2, (227.5, 232.7), (233.1, 227.0)),
    ("Tesla T4", "llama3.2:1b", 4, (386.4, 380.8), (338.1, 335.7)),
    ("Tesla T4", "gemma3:4b", 1, (55.4, 55.2), (49.9, 49.7)),
    ("Tesla T4", "gemma3:4b", 2, (103.3, 103.7), (96.6, 96.7)),
    ("Tesla T4", "gemma3:4b", 4, (140.8, 142.1), (123.9, 123.5)),
    ("Tesla T4", "qwen3:14b", 1, (14.0, 13.9), (13.4, 14.0)),
    ("Tesla T4", "qwen3:14b", 2, (28.9, 28.6), (24.6, 24.9)),
    ("Tesla T4", "qwen3:14b", 4, (47.6, 48.1), (35.9, 36.3)),
    ("Tesla V100", "llama3.2:1b", 1, (336.8, 336.6), (288.7, 284.0)),
    ("Tesla V100", "llama3.2:1b", 2, (628.9, 621.4), (468.2, 487.9)),
    ("Tesla V100", "llama3.2:1b", 4, (976.7, 992.5), (711.6, 687.7)),
    ("Tesla V100", "gemma3:4b", 1, (134.7, 134.8), (128.5, 128.8)),
    ("Tesla V100", "gemma3:4b", 2, (226.9, 226.4), (207.1, 203.1)),
    ("Tesla V100", "gemma3:4b", 4, (310.3, 309.1), (280.2, 283.7)),
    ("Tesla V100", "qwen3:14b", 1, (63.8, 63.8), (63.6, 63.3)),
    ("Tesla V100", "qwen3:14b", 2, (121.8, 121.1), (113.2, 113.2)),
    ("Tesla V100", "qwen3:14b", 4, (178.6, 178.4), (164.8, 164.3)),
]
MODELS = ["llama3.2:1b", "gemma3:4b", "qwen3:14b"]

THEMES = {
    "light": dict(ink="#0b0b0b", soft="#52514e", grid="#e4e3df", page="#ffffff", ours="#eb6834", tint="#f7c9b6", theirs="#2a78d6",
                  models=("#eb6834", "#2a78d6", "#1f9d6b")),
    "dark": dict(ink="#f0efec", soft="#c3c2b7", grid="#3a3a37", page="#0d1117", ours="#d95926", tint="#6e3520", theirs="#3987e5",
                 models=("#f07a45", "#5a9cf0", "#3cc48e")),
}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def text(x, y, s, fill, size=13, anchor="start", weight="400"):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def legend(t, x, y, entries):
    out = []
    for colour, label in entries:
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="3" fill="{colour}"/>')
        out.append(text(x + 18, y, label, t["ink"]))
        x += 34 + 7.2 * len(label)
    return "".join(out)


def bar(x, y, w, h, colour):
    """A bar from x to the right (w > 0) or to the left, its far end rounded."""
    r, d = min(4, abs(w)), 1 if w > 0 else -1
    return (f'<path d="M{x:.1f},{y} h{w - d * r:.1f} a{r},{r} 0 0 {1 if d > 0 else 0} {d * r},{r} v{h - 2 * r} '
            f'a{r},{r} 0 0 {1 if d > 0 else 0} {-d * r},{r} h{-(w - d * r):.1f} z" fill="{colour}"/>')


def svg(width, height, label, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{FONT}" role="img" aria-label="{label}">{body}</svg>\n')


def cards(t):
    left, right, top, pitch, high, most = 124, 610, 44, 22, 13, 3000
    scale = (right - left) / most
    bottom = top + pitch * len(CARDS)
    out = [legend(t, left, 18, [(t["ours"], "one request"), (t["tint"], "four requests at once, in total")])]
    for tick in range(0, most + 1, 500):
        x = left + tick * scale
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{bottom - 4}" stroke="{t["grid"]}"/>')
        out.append(text(x, bottom + 12, f"{tick:,}", t["soft"], 12, "middle"))
    out.append(text(right, bottom + 32, "llama3.2:1b, tokens a second, on a rented card at work (22 and 23 November 2026)", t["soft"], 12, "end"))
    for row, (card, _, one, four) in enumerate(CARDS):
        y = top + row * pitch
        out.append(text(left - 10, y + high - 2, card, t["ink"], 13, "end"))
        out.append(bar(left, y, four * scale, high, t["tint"]))
        out.append(bar(left, y, one * scale, high, t["ours"]))
        out.append(text(left + four * scale + 6, y + high - 2, f"{one:.0f} · {four:,.0f}", t["soft"], 12))
    return svg(720, bottom + 42, cards_sentence(), "".join(out))


def lead(ours, theirs):
    return (sum(ours) / sum(theirs) - 1) * 100


def summary():
    """The figures the README and the chart's label say: all rows, and those behind."""
    leads = [lead(o, t) for _, _, _, o, t in AGAINST]
    behind = [x for x in leads if x < 0]
    by_model = {m: median(lead(o, t) for _, mm, _, o, t in AGAINST if mm == m) for m in MODELS}
    by_requests = {q: median(lead(o, t) for _, _, qq, o, t in AGAINST if qq == q) for q in (1, 2, 4)}
    hosts = list(dict.fromkeys(h for h, *_ in AGAINST))
    return dict(rows=len(leads), hosts=len(hosts), cards=len({h.split(" (")[0] for h in hosts}), median=median(leads),
                behind=len(behind), worst=min(leads), best=max(leads), by_model=by_model, by_requests=by_requests)


def cards_sentence():
    one = sorted(CARDS, key=lambda c: c[2])
    return (f"llama3.2:1b on {len(CARDS)} cards, from {one[0][2]:.0f} tokens a second on a {one[0][0]} to "
            f"{one[-1][2]:.0f} on an {one[-1][0]} with one request")


def against_sentence():
    s = summary()
    models = ", ".join(f"{m} {v:+.0f}%" for m, v in s["by_model"].items())
    return (f"scallama against Ollama on {s['cards']} rented cards, {s['rows']} rows: median {s['median']:+.0f}% ({models}); "
            f"behind in {s['behind']} rows, by up to {-s['worst']:.0f}%")


def against(t):
    """Each host a line, each of its rows a dot (model by colour), the median of the host a tick."""
    hosts = list(dict.fromkeys(h for h, *_ in AGAINST))
    hosts.sort(key=lambda h: median(lead(o, th) for hh, _, _, o, th in AGAINST if hh == h))
    left, right, top, pitch, low, most = 150, 690, 44, 20, -20, 70
    scale = (right - left) / (most - low)
    bottom = top + pitch * len(hosts)
    out = [legend(t, left, 18, [(c, m) for c, m in zip(t["models"], MODELS)] + [(t["soft"], "median of the card")])]
    for tick in range(low, most + 1, 10):
        x = left + (tick - low) * scale
        out.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{bottom - 4}" stroke="{t["soft"] if tick == 0 else t["grid"]}"/>')
        out.append(text(x, bottom + 12, f"{tick:+d}%" if tick else "0", t["soft"], 12, "middle"))
    zero = left - low * scale
    out.append(text(zero - 6, bottom + 30, "Ollama ahead", t["soft"], 12, "end"))
    out.append(text(zero + 6, bottom + 30, "scallama ahead", t["soft"], 12, "start"))
    out.append(text(right, bottom + 50, "1, 2 and 4 requests, tokens a second in total, same host and hour", t["soft"], 12, "end"))
    for row, host in enumerate(hosts):
        y = top + row * pitch + pitch / 2
        if row % 2 == 0:
            out.append(f'<rect x="{left}" y="{y - pitch / 2:.1f}" width="{right - left}" height="{pitch}" fill="{t["grid"]}" opacity="0.35"/>')
        out.append(text(left - 10, y + 4, host, t["ink"], 12, "end"))
        mine = [(m, lead(o, th)) for hh, m, _, o, th in AGAINST if hh == host]
        mid = left + (median(v for _, v in mine) - low) * scale
        out.append(f'<line x1="{mid:.1f}" y1="{y - 7:.1f}" x2="{mid:.1f}" y2="{y + 7:.1f}" stroke="{t["soft"]}" stroke-width="2"/>')
        for m, v in mine:
            x = left + (max(low, min(most, v)) - low) * scale
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{t["models"][MODELS.index(m)]}" fill-opacity="0.85"/>')
    return svg(720, bottom + 60, against_sentence(), "".join(out))


if __name__ == "__main__":
    images = Path("docs/images")
    images.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (images / f"cards-{name}.svg").write_text(cards(theme))
        (images / f"against-{name}.svg").write_text(against(theme))
    s = summary()
    print(cards_sentence())
    print(against_sentence())
    print("median by requests: " + ", ".join(f"{q}: {v:+.1f}%" for q, v in s["by_requests"].items()))
    print("median by model: " + ", ".join(f"{m}: {v:+.1f}%" for m, v in s["by_model"].items()))
    print(f"rows {s['rows']}, hosts {s['hosts']}, cards {s['cards']}, median {s['median']:+.1f}%, behind {s['behind']}, from {s['worst']:+.1f}% to {s['best']:+.1f}%")
