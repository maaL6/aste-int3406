# Phân tích lỗi: span-aste

Sinh bởi `eval/analyze_errors.py` (công cụ chung của nhóm) từ file trong `results/preds`. Loại lỗi theo `eval/error_analysis/README.md`, so khớp theo **văn bản**; P/R/F1 khớp với `eval/aste_eval.py`. Số ghi là trung bình các seed ± một nửa khoảng cách giữa hai seed.

Cách gán: mỗi bộ ba trong đáp án không được dự đoán đúng nhận đúng một loại trong Sai biên, Sai cặp, Sai cảm xúc, Bỏ sót (tổng = số bộ ba bị lỡ); bộ ba dự đoán sai không gắn với bộ ba nào của đáp án là *Dự đoán thừa*. "Sai định dạng" chỉ có ở MvP, không đếm từ file dự đoán.

## 1. Tổng hợp

| Mô hình | Tập | Số seed | P | R | F1 | Sai biên | Sai cặp | Sai cảm xúc | Bỏ sót | Dự đoán thừa |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| span-aste | 14lap | 2 | 62.45 ± 3.07 | 54.71 ± 2.03 | **58.22 ± 0.18** | 24.5 (10.0%) | 5.5 (2.2%) | 60.0 (24.7%) | 155.0 (63.0%) | 95.5 |
| span-aste | 14res | 2 | 74.77 ± 0.12 | 70.37 ± 0.45 | **72.51 ± 0.18** | 48.5 (16.5%) | 9.5 (3.2%) | 47.5 (16.2%) | 189.0 (64.1%) | 140.0 |
| span-aste | 15res | 2 | 62.36 ± 2.52 | 64.33 ± 0.41 | **63.31 ± 1.50** | 35.0 (20.2%) | 1.5 (0.9%) | 35.5 (20.5%) | 101.0 (58.4%) | 118.5 |
| span-aste | 16res | 2 | 67.14 ± 1.07 | 71.50 ± 0.29 | **69.25 ± 0.71** | 29.0 (19.8%) | 6.0 (4.1%) | 46.0 (31.4%) | 65.5 (44.7%) | 105.0 |

Phần trăm trong ngoặc: tỉ lệ trên số bộ ba của đáp án bị lỡ.

## 2. F1 theo nhóm

### 14lap

| Nhóm | Mức | Gold | span-aste |
|---|---|---:|---:|
| Độ dài câu | ≤15 từ | 272 | 68.6 |
| Độ dài câu | 16–30 từ | 212 | 47.5 |
| Độ dài câu | 31–60 từ | 54 | 48.0 |
| Độ dài câu | >60 từ | 3 | 25.0 |
| Số bộ ba trong câu | 1 | 184 | 60.2 |
| Số bộ ba trong câu | 2 | 204 | 59.5 |
| Số bộ ba trong câu | ≥3 | 153 | 53.4 |
| Câu có quan hệ một-nhiều | Không | 276 | 60.5 |
| Câu có quan hệ một-nhiều | Có | 265 | 55.5 |
| Loại khía cạnh | Hiện | 541 | 58.2 |
| Độ dài khía cạnh | 1 từ | 321 | 63.2 |
| Độ dài khía cạnh | ≥2 từ | 220 | 50.5 |
| Độ dài ý kiến | 1 từ | 472 | 62.3 |
| Độ dài ý kiến | ≥2 từ | 69 | 27.0 |
| Độ dài ý kiến (chi tiết) | 1 từ | 472 | 62.3 |
| Độ dài ý kiến (chi tiết) | 2–4 từ | 68 | 27.6 |
| Độ dài ý kiến (chi tiết) | 5–8 từ | 1 | 0.0 |
| Nhãn cảm xúc | POS | 364 | 66.1 |
| Nhãn cảm xúc | NEG | 114 | 57.1 |
| Nhãn cảm xúc | NEU | 63 | 9.7 |
| Khoảng cách khía cạnh–ý kiến | 0–1 từ | 280 | 67.8 |
| Khoảng cách khía cạnh–ý kiến | 2–4 từ | 159 | 54.5 |
| Khoảng cách khía cạnh–ý kiến | ≥5 từ | 102 | 33.6 |

### 14res

| Nhóm | Mức | Gold | span-aste |
|---|---|---:|---:|
| Độ dài câu | ≤15 từ | 451 | 79.7 |
| Độ dài câu | 16–30 từ | 428 | 69.5 |
| Độ dài câu | 31–60 từ | 113 | 54.8 |
| Độ dài câu | >60 từ | 2 | 0.0 |
| Số bộ ba trong câu | 1 | 206 | 68.5 |
| Số bộ ba trong câu | 2 | 344 | 78.2 |
| Số bộ ba trong câu | ≥3 | 444 | 70.0 |
| Câu có quan hệ một-nhiều | Không | 437 | 73.1 |
| Câu có quan hệ một-nhiều | Có | 557 | 72.0 |
| Loại khía cạnh | Hiện | 994 | 72.5 |
| Độ dài khía cạnh | 1 từ | 725 | 76.5 |
| Độ dài khía cạnh | ≥2 từ | 269 | 60.3 |
| Độ dài ý kiến | 1 từ | 903 | 74.3 |
| Độ dài ý kiến | ≥2 từ | 91 | 50.7 |
| Độ dài ý kiến (chi tiết) | 1 từ | 903 | 74.3 |
| Độ dài ý kiến (chi tiết) | 2–4 từ | 91 | 50.7 |
| Nhãn cảm xúc | POS | 773 | 77.4 |
| Nhãn cảm xúc | NEG | 155 | 63.3 |
| Nhãn cảm xúc | NEU | 66 | 20.6 |
| Khoảng cách khía cạnh–ý kiến | 0–1 từ | 520 | 78.2 |
| Khoảng cách khía cạnh–ý kiến | 2–4 từ | 316 | 73.0 |
| Khoảng cách khía cạnh–ý kiến | ≥5 từ | 158 | 51.4 |

### 15res

| Nhóm | Mức | Gold | span-aste |
|---|---|---:|---:|
| Độ dài câu | ≤15 từ | 259 | 71.0 |
| Độ dài câu | 16–30 từ | 165 | 56.0 |
| Độ dài câu | 31–60 từ | 57 | 53.6 |
| Độ dài câu | >60 từ | 4 | 0.0 |
| Số bộ ba trong câu | 1 | 210 | 62.2 |
| Số bộ ba trong câu | 2 | 154 | 61.0 |
| Số bộ ba trong câu | ≥3 | 121 | 68.8 |
| Câu có quan hệ một-nhiều | Không | 307 | 61.6 |
| Câu có quan hệ một-nhiều | Có | 178 | 66.6 |
| Loại khía cạnh | Hiện | 485 | 63.3 |
| Độ dài khía cạnh | 1 từ | 348 | 65.8 |
| Độ dài khía cạnh | ≥2 từ | 137 | 57.7 |
| Độ dài ý kiến | 1 từ | 421 | 66.5 |
| Độ dài ý kiến | ≥2 từ | 64 | 43.5 |
| Độ dài ý kiến (chi tiết) | 1 từ | 421 | 66.5 |
| Độ dài ý kiến (chi tiết) | 2–4 từ | 61 | 45.7 |
| Độ dài ý kiến (chi tiết) | 5–8 từ | 3 | 18.3 |
| Nhãn cảm xúc | POS | 317 | 68.5 |
| Nhãn cảm xúc | NEG | 143 | 55.2 |
| Nhãn cảm xúc | NEU | 25 | 23.2 |
| Khoảng cách khía cạnh–ý kiến | 0–1 từ | 263 | 70.8 |
| Khoảng cách khía cạnh–ý kiến | 2–4 từ | 162 | 59.8 |
| Khoảng cách khía cạnh–ý kiến | ≥5 từ | 60 | 40.2 |

### 16res

| Nhóm | Mức | Gold | span-aste |
|---|---|---:|---:|
| Độ dài câu | ≤15 từ | 291 | 77.6 |
| Độ dài câu | 16–30 từ | 173 | 60.7 |
| Độ dài câu | 31–60 từ | 47 | 52.5 |
| Độ dài câu | >60 từ | 3 | 50.0 |
| Số bộ ba trong câu | 1 | 192 | 64.6 |
| Số bộ ba trong câu | 2 | 194 | 73.5 |
| Số bộ ba trong câu | ≥3 | 128 | 70.3 |
| Câu có quan hệ một-nhiều | Không | 310 | 69.2 |
| Câu có quan hệ một-nhiều | Có | 204 | 69.4 |
| Loại khía cạnh | Hiện | 514 | 69.2 |
| Độ dài khía cạnh | 1 từ | 385 | 70.8 |
| Độ dài khía cạnh | ≥2 từ | 129 | 64.8 |
| Độ dài ý kiến | 1 từ | 460 | 73.0 |
| Độ dài ý kiến | ≥2 từ | 54 | 36.4 |
| Độ dài ý kiến (chi tiết) | 1 từ | 460 | 73.0 |
| Độ dài ý kiến (chi tiết) | 2–4 từ | 50 | 38.1 |
| Độ dài ý kiến (chi tiết) | 5–8 từ | 4 | 0.0 |
| Nhãn cảm xúc | POS | 407 | 74.9 |
| Nhãn cảm xúc | NEG | 78 | 55.8 |
| Nhãn cảm xúc | NEU | 29 | 7.5 |
| Khoảng cách khía cạnh–ý kiến | 0–1 từ | 296 | 74.9 |
| Khoảng cách khía cạnh–ý kiến | 2–4 từ | 153 | 65.8 |
| Khoảng cách khía cạnh–ý kiến | ≥5 từ | 65 | 51.6 |

## 3. Ma trận nhầm lẫn cảm xúc (seed 0, chỉ các cặp khía cạnh–ý kiến đúng)

**span-aste · 14lap**

| Đáp án \ Dự đoán | POS | NEG | NEU |
|---|---:|---:|---:|
| POS | 225 | 16 | 11 |
| NEG | 2 | 76 | 4 |
| NEU | 13 | 21 | 6 |

**span-aste · 14res**

| Đáp án \ Dự đoán | POS | NEG | NEU |
|---|---:|---:|---:|
| POS | 598 | 7 | 7 |
| NEG | 11 | 94 | 4 |
| NEU | 16 | 6 | 12 |

**span-aste · 15res**

| Đáp án \ Dự đoán | POS | NEG | NEU |
|---|---:|---:|---:|
| POS | 233 | 8 | 0 |
| NEG | 14 | 76 | 1 |
| NEU | 9 | 6 | 1 |

**span-aste · 16res**

| Đáp án \ Dự đoán | POS | NEG | NEU |
|---|---:|---:|---:|
| POS | 311 | 17 | 1 |
| NEG | 6 | 53 | 4 |
| NEU | 8 | 12 | 2 |

## 4. Ví dụ

### span-aste · 14lap · seed 0

**Sai biên** (26 trường hợp)

- `14lap-test-22` — It has so much more speed and the screen is very sharp .
  - đáp án: `(speed | much more | POS)` · dự đoán: `(speed | more | POS)` — lệch biên ý kiến
- `14lap-test-26` — Keyboard responds well to presses .
  - đáp án: `(keyboard | responds well | POS)` · dự đoán: `(keyboard | well | POS)` — lệch biên ý kiến
- `14lap-test-52` — It is very easy to integrate bluetooth devices , and USB devices are recognized almost instantly .
  - đáp án: `(integrate bluetooth devices | easy | POS)` · dự đoán: `(bluetooth devices | easy | POS)` — lệch biên khía cạnh

**Sai cặp** (5 trường hợp)

- `14lap-test-8` — I am pleased with the fast log on , speedy WiFi connection and the long battery life ( > 6 hrs ) .
  - đáp án: `(wifi connection | pleased | POS)` · khía cạnh nằm trong (wifi connection | speedy | POS); ý kiến nằm trong (log on | pleased | POS)
- `14lap-test-8` — I am pleased with the fast log on , speedy WiFi connection and the long battery life ( > 6 hrs ) .
  - đáp án: `(battery life | pleased | POS)` · khía cạnh nằm trong (battery life | long | POS); ý kiến nằm trong (log on | pleased | POS)
- `14lap-test-15` — Strong build though which really adds to its durability .
  - đáp án: `(durability | strong | POS)` · khía cạnh nằm trong (durability | adds | POS); ý kiến nằm trong (build | strong | POS)

**Sai cảm xúc** (67 trường hợp)

- `14lap-test-9` — The Apple engineers have not yet discovered the delete key .
  - đáp án: `(delete key | not yet discovered | NEG)` · dự đoán: `(delete key | not yet discovered | NEU)` — NEG -> NEU
- `14lap-test-19` — The baterry is very longer .
  - đáp án: `(baterry | longer | POS)` · dự đoán: `(baterry | longer | NEG)` — POS -> NEG
- `14lap-test-42` — However , I can refute that OSX is `` FAST '' .
  - đáp án: `(osx | fast | NEG)` · dự đoán: `(osx | fast | POS)` — NEG -> POS

**Bỏ sót** (136 trường hợp)

- `14lap-test-1` — tech support would not fix the problem unless I bought your plan for $ 150 plus .
  - đáp án: `(tech support | not fix | NEG)` · dự đoán: `—`
- `14lap-test-3` — Did not enjoy the new Windows 8 and touchscreen functions .
  - đáp án: `(touchscreen functions | not enjoy | NEG)` · dự đoán: `—`
- `14lap-test-7` — Sure it 's not light and slim but the features make up for it 100 % .
  - đáp án: `(features | not light and slim | POS)` · dự đoán: `—`

**Dự đoán thừa** (117 trường hợp)

- `14lap-test-3` — Did not enjoy the new Windows 8 and touchscreen functions .
  - đáp án: `—` · dự đoán: `(windows 8 | did not enjoy | NEG)`
- `14lap-test-3` — Did not enjoy the new Windows 8 and touchscreen functions .
  - đáp án: `—` · dự đoán: `(windows 8 | new | NEU)`
- `14lap-test-7` — Sure it 's not light and slim but the features make up for it 100 % .
  - đáp án: `—` · dự đoán: `(features | make up | POS)`

### span-aste · 14res · seed 0

**Sai biên** (55 trường hợp)

- `14res-test-9` — I love the drinks , esp lychee martini , and the food is also VERY good .
  - đáp án: `(lychee martini | love | POS)` · dự đoán: `(esp lychee martini | love | POS)` — lệch biên khía cạnh
- `14res-test-13` — The sangria 's - watered down .
  - đáp án: `(sangria | watered down | NEG)` · dự đoán: `(sangria | watered | NEU)` — lệch biên ý kiến
- `14res-test-17` — The portions of the food that came out were mediocre .
  - đáp án: `(portions of the food | mediocre | NEU)` · dự đoán: `(portions | mediocre | NEU)` — lệch biên khía cạnh

**Sai cặp** (6 trường hợp)

- `14res-test-104` — The service is great , my soup always arrives nice and hot .
  - đáp án: `(soup | great | POS)` · khía cạnh nằm trong (soup | nice | POS); ý kiến nằm trong (service | great | POS)
- `14res-test-199` — The skillfully chosen Portuguese cheese cart paired with quality port provides the perfect Iberian ending .
  - đáp án: `(portuguese cheese cart | perfect | POS)` · khía cạnh nằm trong (portuguese cheese cart | skillfully chosen | POS); ý kiến nằm trong (port | perfect | POS)
- `14res-test-285` — They have wheat crusted pizza made with really fresh and yummy ingredients .
  - đáp án: `(ingredients | fresh | POS)` · khía cạnh nằm trong (ingredients | yummy | POS); ý kiến nằm trong (wheat crusted pizza | fresh | POS)

**Sai cảm xúc** (51 trường hợp)

- `14res-test-4` — Certainly not the best sushi in New York , however , it is always fresh , and the place is very clean , sterile .
  - đáp án: `(place | clean | POS)` · dự đoán: `(place | clean | NEG)` — POS -> NEG
- `14res-test-28` — How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners !
  - đáp án: `(lunch | power | NEG)` · dự đoán: `(lunch | power | POS)` — NEG -> POS
- `14res-test-28` — How pretentious and inappropriate for MJ Grill to claim that it provides power lunch and dinners !
  - đáp án: `(dinners | power | NEG)` · dự đoán: `(dinners | power | POS)` — NEG -> POS

**Bỏ sót** (178 trường hợp)

- `14res-test-11` — Once we sailed , the top-notch food and live entertainment sold us on a unforgettable evening .
  - đáp án: `(live entertainment | top-notch | POS)` · dự đoán: `—`
- `14res-test-24` — If you 're craving some serious indian food and desire a cozy ambiance , this is quiet and exquisite choice .
  - đáp án: `(indian food | serious | POS)` · dự đoán: `—`
- `14res-test-26` — It was pleasantly uncrowded , the service was delightful , the garden adorable , the food ( from appetizers to entrees ) was delectable .
  - đáp án: `(food | delectable | POS)` · dự đoán: `—`

**Dự đoán thừa** (133 trường hợp)

- `14res-test-4` — Certainly not the best sushi in New York , however , it is always fresh , and the place is very clean , sterile .
  - đáp án: `—` · dự đoán: `(sushi | not the best | NEG)`
- `14res-test-4` — Certainly not the best sushi in New York , however , it is always fresh , and the place is very clean , sterile .
  - đáp án: `—` · dự đoán: `(sushi | fresh | POS)`
- `14res-test-4` — Certainly not the best sushi in New York , however , it is always fresh , and the place is very clean , sterile .
  - đáp án: `—` · dự đoán: `(place | sterile | NEG)`

