# Câu mà các mô hình dự đoán khác nhau

Sinh bởi `eval/analyze_errors.py --compare-md`. Mô hình: gts-bert, emcgcn, span-aste, mvp. So khớp theo văn bản. Một mô hình "đúng" ở một câu khi dự đoán trùng đáp án (không thiếu, không thừa) ở **mọi seed**, "sai" khi sai ở mọi seed; câu mà kết quả đổi theo seed không được xếp vào nhóm nào. Dự đoán in ra là của seed đầu tiên; cột `*_loi_cac_seed` trong file CSV đi kèm có loại lỗi của từng seed.

## 14lap · seed 0, 1

305 câu ≤ 30 từ có đáp án; 43 câu có kết quả ổn định qua các seed và khác nhau giữa các mô hình.

### Chỉ emcgcn đúng (1 câu)

- `14lap-test-291` — The nicest part is the low heat output and ultra quiet operation .
  - đáp án: `(heat output | nicest | POS); (heat output | low | POS); (operation | nicest | POS); (operation | quiet | POS)`
  - gts-bert: `(heat output | low | POS); (operation | ultra quiet | POS)` — Sai biên 1, Bỏ sót 2
  - emcgcn: `(heat output | nicest | POS); (heat output | low | POS); (operation | nicest | POS); (operation | quiet | POS)` ✓
  - span-aste: `(heat output | low | POS); (operation | quiet | POS)` — Bỏ sót 2
  - mvp: `(heat output | nicest | POS); (operation | quiet | POS); (heat output | low | POS)` — Sai cặp 1

### Chỉ mvp đúng (18 câu)

- `14lap-test-273` — User upgradeable RAM and HDD .
  - đáp án: `(ram | upgradeable | POS); (hdd | upgradeable | POS)`
  - gts-bert: `(upgradeable ram | user | POS)` — Bỏ sót 2, Dự đoán thừa 1
  - emcgcn: `—` — Bỏ sót 2
  - span-aste: `—` — Bỏ sót 2
  - mvp: `(ram | upgradeable | POS); (hdd | upgradeable | POS)` ✓
- `14lap-test-189` — It 's absolutely wonderful and worth the price !
  - đáp án: `(price | wonderful | POS); (price | worth | POS)`
  - gts-bert: `(price | worth | POS)` — Bỏ sót 1
  - emcgcn: `(price | worth | POS)` — Bỏ sót 1
  - span-aste: `(price | worth | POS)` — Bỏ sót 1
  - mvp: `(price | wonderful | POS); (price | worth | POS)` ✓
- `14lap-test-100` — The new os is great on my macbook pro !
  - đáp án: `(os | great | POS)`
  - gts-bert: `(os | new | POS); (os | great | POS)` — Dự đoán thừa 1
  - emcgcn: `(os | new | POS); (os | great | POS)` — Dự đoán thừa 1
  - span-aste: `(os | new | POS); (os | great | POS)` — Dự đoán thừa 1
  - mvp: `(os | great | POS)` ✓
- `14lap-test-112` — Harddrive was in poor condition , had to replace it .
  - đáp án: `(harddrive | poor | NEG)`
  - gts-bert: `(harddrive | poor condition | NEG)` — Sai biên 1
  - emcgcn: `(harddrive | poor | NEG); (harddrive | replace | NEG)` — Dự đoán thừa 1
  - span-aste: `(harddrive | poor | NEG); (harddrive | poor condition | NEG)` — Dự đoán thừa 1
  - mvp: `(harddrive | poor | NEG)` ✓

### Chỉ gts-bert sai (1 câu)

- `14lap-test-297` — I like the brightness and adjustments .
  - đáp án: `(brightness | like | POS); (adjustments | like | POS)`
  - gts-bert: `(brightness | like | POS)` — Bỏ sót 1
  - emcgcn: `(brightness | like | POS); (adjustments | like | POS)` ✓
  - span-aste: `(brightness | like | POS); (adjustments | like | POS)` ✓
  - mvp: `(brightness | like | POS); (adjustments | like | POS)` ✓

### Chỉ emcgcn sai (5 câu)

- `14lap-test-72` — Set up was a breeze .
  - đáp án: `(set up | breeze | POS)`
  - gts-bert: `(set up | breeze | POS)` ✓
  - emcgcn: `(set up | a breeze | POS)` — Sai biên 1
  - span-aste: `(set up | breeze | POS)` ✓
  - mvp: `(set up | breeze | POS)` ✓
- `14lap-test-61` — It is a great size and amazing windows 8 included !
  - đáp án: `(size | great | POS); (windows 8 | amazing | POS)`
  - gts-bert: `(size | great | POS); (windows 8 | amazing | POS)` ✓
  - emcgcn: `(size | great | POS); (windows 8 included | amazing | POS)` — Sai biên 1
  - span-aste: `(size | great | POS); (windows 8 | amazing | POS)` ✓
  - mvp: `(size | great | POS); (windows 8 | amazing | POS)` ✓
- `14lap-test-211` — The unibody construction really does feel lot more solid than Apple 's previous laptops .
  - đáp án: `(unibody construction | solid | POS)`
  - gts-bert: `(unibody construction | solid | POS)` ✓
  - emcgcn: `(unibody construction | more | POS); (unibody construction | solid | POS)` — Dự đoán thừa 1
  - span-aste: `(unibody construction | solid | POS)` ✓
  - mvp: `(unibody construction | solid | POS)` ✓
- `14lap-test-154` — Price was higher when purchased on MAC when compared to price showing on PC when I bought this product .
  - đáp án: `(price | higher | NEG)`
  - gts-bert: `(price | higher | NEG)` ✓
  - emcgcn: `(price | higher | POS)` — Sai cảm xúc 1
  - span-aste: `(price | higher | NEG)` ✓
  - mvp: `(price | higher | NEG)` ✓

### Chỉ span-aste sai (1 câu)

- `14lap-test-141` — It 's fast at loading the internet .
  - đáp án: `(loading the internet | fast | POS)`
  - gts-bert: `(loading the internet | fast | POS)` ✓
  - emcgcn: `(loading the internet | fast | POS)` ✓
  - span-aste: `(loading | fast | POS)` — Sai biên 1
  - mvp: `(loading the internet | fast | POS)` ✓

### Chỉ mvp sai (8 câu)

- `14lap-test-64` — Also stunning colors and speedy
  - đáp án: `(colors | stunning | POS)`
  - gts-bert: `(colors | stunning | POS)` ✓
  - emcgcn: `(colors | stunning | POS)` ✓
  - span-aste: `(colors | stunning | POS)` ✓
  - mvp: `(colors | stunning | POS); (colors | speedy | POS)` — Dự đoán thừa 1
- `14lap-test-129` — I like the lighted screen at night .
  - đáp án: `(lighted screen | like | POS)`
  - gts-bert: `(lighted screen | like | POS)` ✓
  - emcgcn: `(lighted screen | like | POS)` ✓
  - span-aste: `(lighted screen | like | POS)` ✓
  - mvp: `(screen | like | POS)` — Sai biên 1
- `14lap-test-306` — I am loving the fast performance also .
  - đáp án: `(performance | loving | POS); (performance | fast | POS)`
  - gts-bert: `(performance | loving | POS); (performance | fast | POS)` ✓
  - emcgcn: `(performance | loving | POS); (performance | fast | POS)` ✓
  - span-aste: `(performance | loving | POS); (performance | fast | POS)` ✓
  - mvp: `(performance | loving | POS)` — Bỏ sót 1
- `14lap-test-123` — I was amazed at how fast the delivery was .
  - đáp án: `(delivery | amazed | POS); (delivery | fast | POS)`
  - gts-bert: `(delivery | amazed | POS); (delivery | fast | POS)` ✓
  - emcgcn: `(delivery | amazed | POS); (delivery | fast | POS)` ✓
  - span-aste: `(delivery | amazed | POS); (delivery | fast | POS)` ✓
  - mvp: `(delivery | fast | POS)` — Bỏ sót 1

## 14res · seed 0, 1

458 câu ≤ 30 từ có đáp án; 54 câu có kết quả ổn định qua các seed và khác nhau giữa các mô hình.

### Chỉ emcgcn đúng (3 câu)

- `14res-test-11` — Once we sailed , the top-notch food and live entertainment sold us on a unforgettable evening .
  - đáp án: `(food | top-notch | POS); (live entertainment | top-notch | POS)`
  - gts-bert: `(food | top-notch | POS)` — Bỏ sót 1
  - emcgcn: `(food | top-notch | POS); (live entertainment | top-notch | POS)` ✓
  - span-aste: `(food | top-notch | POS)` — Bỏ sót 1
  - mvp: `(food | top-notch | POS); (live entertainment | top-notch | POS); (evening | unforgettable | POS)` — Dự đoán thừa 1
- `14res-test-287` — the icing MADE this cake , it was fluffy , not ultra sweet , creamy and light .
  - đáp án: `(cake | fluffy | POS); (cake | not ultra sweet | POS); (cake | creamy | POS); (cake | light | POS)`
  - gts-bert: `(icing | fluffy | NEG); (icing | not ultra sweet | NEG); (icing | creamy | NEG); (cake | fluffy | NEG); (cake | not ultra sweet | NEG); (cake | creamy | NEG)` — Sai cảm xúc 3, Bỏ sót 1, Dự đoán thừa 3
  - emcgcn: `(cake | fluffy | POS); (cake | not ultra sweet | POS); (cake | creamy | POS); (cake | light | POS)` ✓
  - span-aste: `(cake | fluffy | NEU); (cake | not ultra sweet | NEU)` — Sai cảm xúc 2, Bỏ sót 2
  - mvp: `(icing | fluffy | POS); (cake | not ultra sweet | POS); (cake | creamy | POS); (cake | light | POS)` — Sai cặp 1, Dự đoán thừa 1
- `14res-test-487` — Sweet Irish bartender is always happy and able to bring a smile to my friends a my face .
  - đáp án: `(bartender | sweet | POS); (bartender | happy | POS)`
  - gts-bert: `(irish bartender | sweet | POS); (irish bartender | happy | POS)` — Sai biên 2
  - emcgcn: `(bartender | sweet | POS); (bartender | happy | POS)` ✓
  - span-aste: `(irish bartender | sweet | POS)` — Sai biên 1, Bỏ sót 1
  - mvp: `(bartender | happy | POS)` — Bỏ sót 1

### Chỉ span-aste đúng (3 câu)

- `14res-test-290` — The wine list is extensive , well priced and covers alot of regions .
  - đáp án: `(wine list | extensive | POS); (priced | well | POS)`
  - gts-bert: `(wine list | extensive | POS); (wine list | well | POS); (priced | well | POS)` — Dự đoán thừa 1
  - emcgcn: `(wine list | extensive | POS); (wine list | well | POS); (priced | well | POS)` — Dự đoán thừa 1
  - span-aste: `(wine list | extensive | POS); (priced | well | POS)` ✓
  - mvp: `(wine list | extensive | POS); (wine list | well priced | POS); (priced | well | POS)` — Dự đoán thừa 1
- `14res-test-153` — The food is all-around good , with the rolls usually excellent and the sushi/sashimi not quite on the same level .
  - đáp án: `(food | good | POS); (rolls | excellent | POS)`
  - gts-bert: `(food | good | POS); (rolls | excellent | POS); (sushi/sashimi | not quite | NEG)` — Dự đoán thừa 1
  - emcgcn: `(food | good | POS); (rolls | excellent | POS); (sushi/sashimi | not quite on the same level | NEG)` — Dự đoán thừa 1
  - span-aste: `(food | good | POS); (rolls | excellent | POS)` ✓
  - mvp: `(food | good | POS); (rolls | excellent | POS); (sushi/sashimi | not quite on the same level | NEG)` — Dự đoán thừa 1
- `14res-test-435` — Not only was the sushi fresh , they also served other entrees allowed each guest something to choose from and we all left happy ( try the duck !
  - đáp án: `(sushi | fresh | POS); (duck | try | POS)`
  - gts-bert: `(sushi | fresh | POS); (duck | happy | POS); (duck | try | POS)` — Dự đoán thừa 1
  - emcgcn: `(sushi | fresh | POS); (duck | happy | POS); (duck | try | POS)` — Dự đoán thừa 1
  - span-aste: `(sushi | fresh | POS); (duck | try | POS)` ✓
  - mvp: `(sushi | fresh | POS); (entrees | other | POS); (duck | happy | POS)` — Bỏ sót 1, Dự đoán thừa 2

### Chỉ mvp đúng (19 câu)

- `14res-test-13` — The sangria 's - watered down .
  - đáp án: `(sangria | watered down | NEG)`
  - gts-bert: `(sangria | watered down | POS)` — Sai cảm xúc 1
  - emcgcn: `(sangria | watered down | POS)` — Sai cảm xúc 1
  - span-aste: `(sangria | watered | NEU)` — Sai biên 1
  - mvp: `(sangria | watered down | NEG)` ✓
- `14res-test-61` — I was pleasantly surprised at the taste .
  - đáp án: `(taste | pleasantly surprised | POS)`
  - gts-bert: `(taste | surprised | POS)` — Sai biên 1
  - emcgcn: `(taste | surprised | POS)` — Sai biên 1
  - span-aste: `(taste | surprised | POS)` — Sai biên 1
  - mvp: `(taste | pleasantly surprised | POS)` ✓
- `14res-test-296` — I asked for a simple medium rare steak .
  - đáp án: `(steak | simple medium rare | NEU)`
  - gts-bert: `(steak | simple medium rare | POS)` — Sai cảm xúc 1
  - emcgcn: `(steak | simple | POS); (steak | medium rare | POS)` — Sai biên 1, Dự đoán thừa 1
  - span-aste: `(steak | simple medium rare | POS)` — Sai cảm xúc 1
  - mvp: `(steak | simple medium rare | NEU)` ✓
- `14res-test-44` — The menu is interesting and quite reasonably priced .
  - đáp án: `(menu | interesting | POS); (menu | reasonably priced | POS); (priced | reasonably | POS)`
  - gts-bert: `(menu | interesting | POS); (menu | reasonably | POS); (priced | reasonably | POS)` — Sai biên 1
  - emcgcn: `(menu | interesting | POS); (menu | reasonably | POS); (priced | reasonably | POS)` — Sai biên 1
  - span-aste: `(menu | interesting | POS); (priced | reasonably | POS)` — Bỏ sót 1
  - mvp: `(menu | interesting | POS); (menu | reasonably priced | POS); (priced | reasonably | POS)` ✓

### Chỉ gts-bert sai (3 câu)

- `14res-test-192` — The sauce is zesty and flavorful and the crust is nice and crispy .
  - đáp án: `(sauce | zesty | POS); (sauce | flavorful | POS); (crust | nice | POS); (crust | crispy | POS)`
  - gts-bert: `(sauce | zesty | POS); (crust | nice | POS); (crust | crispy | POS)` — Bỏ sót 1
  - emcgcn: `(sauce | zesty | POS); (sauce | flavorful | POS); (crust | nice | POS); (crust | crispy | POS)` ✓
  - span-aste: `(sauce | zesty | POS); (sauce | flavorful | POS); (crust | nice | POS); (crust | crispy | POS)` ✓
  - mvp: `(sauce | zesty | POS); (sauce | flavorful | POS); (crust | nice | POS); (crust | crispy | POS)` ✓
- `14res-test-1` — I have to say they have one of the fastest delivery times in the city .
  - đáp án: `(delivery times | fastest | POS)`
  - gts-bert: `(delivery | fastest | POS)` — Sai biên 1
  - emcgcn: `(delivery times | fastest | POS)` ✓
  - span-aste: `(delivery times | fastest | POS)` ✓
  - mvp: `(delivery times | fastest | POS)` ✓
- `14res-test-293` — Speedy delivers , great food , decent prices , and friendly service combine to ensure an enjoyable repast .
  - đáp án: `(delivers | speedy | POS); (food | great | POS); (prices | decent | POS); (service | friendly | POS); (repast | enjoyable | POS)`
  - gts-bert: `(food | great | POS); (prices | decent | POS); (service | friendly | POS); (repast | enjoyable | POS)` — Bỏ sót 1
  - emcgcn: `(delivers | speedy | POS); (food | great | POS); (prices | decent | POS); (service | friendly | POS); (repast | enjoyable | POS)` ✓
  - span-aste: `(delivers | speedy | POS); (food | great | POS); (prices | decent | POS); (service | friendly | POS); (repast | enjoyable | POS)` ✓
  - mvp: `(delivers | speedy | POS); (food | great | POS); (prices | decent | POS); (service | friendly | POS); (repast | enjoyable | POS)` ✓

### Chỉ emcgcn sai (4 câu)

- `14res-test-258` — Save room for deserts - they 're to die for .
  - đáp án: `(deserts | die for | POS)`
  - gts-bert: `(deserts | die for | POS)` ✓
  - emcgcn: `(deserts | die | POS)` — Sai biên 1
  - span-aste: `(deserts | die for | POS)` ✓
  - mvp: `(deserts | die for | POS)` ✓
- `14res-test-151` — everything is scrumptious , from the excellent service by cute waitresses , to the extremely lush atmosphere .
  - đáp án: `(service | excellent | POS); (waitresses | cute | POS); (atmosphere | lush | POS)`
  - gts-bert: `(service | excellent | POS); (waitresses | cute | POS); (atmosphere | lush | POS)` ✓
  - emcgcn: `(service | excellent | POS); (waitresses | excellent | POS); (waitresses | cute | POS); (atmosphere | scrumptious | POS); (atmosphere | lush | POS)` — Dự đoán thừa 2
  - span-aste: `(service | excellent | POS); (waitresses | cute | POS); (atmosphere | lush | POS)` ✓
  - mvp: `(service | excellent | POS); (waitresses | cute | POS); (atmosphere | lush | POS)` ✓
- `14res-test-353` — The cold sesame noodles , which are a freebie when you order $ 10+ , are delectable .
  - đáp án: `(cold sesame noodles | delectable | POS)`
  - gts-bert: `(cold sesame noodles | delectable | POS)` ✓
  - emcgcn: `(cold sesame noodles | freebie | POS); (cold sesame noodles | delectable | POS)` — Dự đoán thừa 1
  - span-aste: `(cold sesame noodles | delectable | POS)` ✓
  - mvp: `(cold sesame noodles | delectable | POS)` ✓
- `14res-test-365` — My gf 's duck confitte was very solid as well , although i have little base of reference .
  - đáp án: `(duck confitte | solid | POS)`
  - gts-bert: `(duck confitte | solid | POS)` ✓
  - emcgcn: `(gf | solid | POS); (duck confitte | solid | POS)` — Dự đoán thừa 1
  - span-aste: `(duck confitte | solid | POS)` ✓
  - mvp: `(duck confitte | solid | POS)` ✓

### Chỉ span-aste sai (4 câu)

- `14res-test-35` — The gnocchi literally melts in your mouth !
  - đáp án: `(gnocchi | melts | POS)`
  - gts-bert: `(gnocchi | melts | POS)` ✓
  - emcgcn: `(gnocchi | melts | POS)` ✓
  - span-aste: `—` — Bỏ sót 1
  - mvp: `(gnocchi | melts | POS)` ✓
- `14res-test-274` — now called nikki sushi , sushi is OK .
  - đáp án: `(sushi | ok | NEU)`
  - gts-bert: `(sushi | ok | NEU)` ✓
  - emcgcn: `(sushi | ok | NEU)` ✓
  - span-aste: `(nikki sushi | ok | NEU); (nikki sushi , sushi | ok | NEU); (sushi | ok | NEU)` — Dự đoán thừa 2
  - mvp: `(sushi | ok | NEU)` ✓
- `14res-test-97` — The falafal was rather over cooked and dried but the chicken was fine .
  - đáp án: `(falafal | over cooked | NEG); (falafal | dried | NEG); (chicken | fine | POS)`
  - gts-bert: `(falafal | over cooked | NEG); (falafal | dried | NEG); (chicken | fine | POS)` ✓
  - emcgcn: `(falafal | over cooked | NEG); (falafal | dried | NEG); (chicken | fine | POS)` ✓
  - span-aste: `(falafal | over cooked | NEG); (falafal | over cooked and dried | NEG); (chicken | fine | POS)` — Sai biên 1
  - mvp: `(falafal | over cooked | NEG); (falafal | dried | NEG); (chicken | fine | POS)` ✓
- `14res-test-166` — Malted Milk Ball Gelato - have you ever in your life heard of anything so ridiculously wonderful ?
  - đáp án: `(malted milk ball gelato | wonderful | POS)`
  - gts-bert: `(malted milk ball gelato | wonderful | POS)` ✓
  - emcgcn: `(malted milk ball gelato | wonderful | POS)` ✓
  - span-aste: `—` — Bỏ sót 1
  - mvp: `(malted milk ball gelato | wonderful | POS)` ✓

### Chỉ mvp sai (11 câu)

- `14res-test-226` — Reasonably priced with very fresh sushi .
  - đáp án: `(priced | reasonably | POS); (sushi | fresh | POS)`
  - gts-bert: `(priced | reasonably | POS); (sushi | fresh | POS)` ✓
  - emcgcn: `(priced | reasonably | POS); (sushi | fresh | POS)` ✓
  - span-aste: `(priced | reasonably | POS); (sushi | fresh | POS)` ✓
  - mvp: `(priced | reasonably priced | POS); (sushi | fresh | POS)` — Sai biên 1
- `14res-test-231` — Host and Hostess was quite rude .
  - đáp án: `(host | rude | NEG); (hostess | rude | NEG)`
  - gts-bert: `(host | rude | NEG); (hostess | rude | NEG)` ✓
  - emcgcn: `(host | rude | NEG); (hostess | rude | NEG)` ✓
  - span-aste: `(host | rude | NEG); (hostess | rude | NEG)` ✓
  - mvp: `(host | rude | NEG)` — Bỏ sót 1
- `14res-test-175` — the food is delicious and highly recommended .
  - đáp án: `(food | delicious | POS); (food | recommended | POS)`
  - gts-bert: `(food | delicious | POS); (food | recommended | POS)` ✓
  - emcgcn: `(food | delicious | POS); (food | recommended | POS)` ✓
  - span-aste: `(food | delicious | POS); (food | recommended | POS)` ✓
  - mvp: `(food | delicious | POS); (food | highly recommended | POS)` — Sai biên 1
- `14res-test-283` — Cool atmosphere but such a let down .
  - đáp án: `(atmosphere | cool | POS)`
  - gts-bert: `(atmosphere | cool | POS)` ✓
  - emcgcn: `(atmosphere | cool | POS)` ✓
  - span-aste: `(atmosphere | cool | POS)` ✓
  - mvp: `(atmosphere | cool | POS); (atmosphere | let down | NEG)` — Dự đoán thừa 1

