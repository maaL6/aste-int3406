# Lời thuyết trình

Tổng thời gian: 13 phút cho 13 trang. Tốc độ nói khoảng 190 tiếng mỗi phút. Trang 1 và trang 13 chỉ lướt qua, mỗi trang khoảng 10 giây.

Hai người nói: **người 1** trình bày bài toán và các phương pháp (trang 1 đến 7, 6 phút 40 giây); **người 2** trình bày kết quả, phân tích và kết luận (trang 8 đến 13, 6 phút 20 giây).

| Trang | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
|---|---|---|---|---|
| 1 | Người 1 | Tiêu đề | 0:10 | 0:10 |
| 2 | Người 1 | Bài toán và dữ liệu | 1:00 | 1:10 |
| 3 | Người 1 | Bốn hướng tiếp cận | 1:20 | 2:30 |
| 4 | Người 1 | GTS | 0:50 | 3:20 |
| 5 | Người 1 | EMC-GCN | 1:10 | 4:30 |
| 6 | Người 1 | Span-ASTE | 1:00 | 5:30 |
| 7 | Người 1 | MvP | 1:10 | 6:40 |
| 8 | Người 2 | Kết quả F1 | 1:15 | 7:55 |
| 9 | Người 2 | Chi phí suy luận | 1:00 | 8:55 |
| 10 | Người 2 | So sánh với số công bố | 1:00 | 9:55 |
| 11 | Người 2 | Phân tích lỗi | 1:25 | 11:20 |
| 12 | Người 2 | Đối chiếu giả thuyết và kết luận | 1:30 | 12:50 |
| 13 | Người 2 | Phân chia công việc | 0:10 | 13:00 |

---

## Trang 1 (người 1). Tiêu đề (0:10)

Chúng em xin chào cô và các bạn. Nhóm em trình bày đề tài so sánh các phương pháp trích xuất bộ ba khía cạnh, ý kiến, cảm xúc, gọi tắt là ASTE.

## Trang 2 (người 1). Bài toán và dữ liệu (1:00)

Trước hết là bài toán. Đầu vào là một câu đánh giá. Đầu ra là tập các bộ ba, mỗi bộ ba gồm khía cạnh được nhắc tới, từ ngữ ý kiến về khía cạnh đó, và cảm xúc là tích cực, tiêu cực hay trung tính.

Ví dụ trong câu trên màn hình, từ "strong" là ý kiến cho cả hai khía cạnh "build" và "durability", nên đáp án có hai bộ ba, đều tích cực.

Cái khó là mô hình phải đúng ba việc cùng lúc: tìm đúng biên của cụm từ, ghép đúng khía cạnh với ý kiến, và gán đúng cảm xúc. Sai một trong ba thì cả bộ ba bị tính là sai.

Nhóm dùng bộ ASTE-Data-V2, gồm bốn tập: một tập về laptop và ba tập về nhà hàng, mỗi tập khoảng một nghìn câu huấn luyện. Độ đo là precision, recall và F1 trên tập test.

## Trang 3 (người 1). Bốn hướng tiếp cận (1:20)

Bài toán này đã được giải theo nhiều hướng, và nhóm chọn bảy phương pháp thuộc bốn hướng.

Ba paper chính, in đậm trong bảng, đại diện cho ba hướng học sâu: EMC-GCN cho hướng gán nhãn trên lưới, Span-ASTE cho hướng trích xuất theo span, và MvP cho hướng sinh văn bản. Nhóm chạy thêm GTS, là mô hình đời trước của hướng gán nhãn lưới, với hai bản BiLSTM và BERT.

Ngoài ra nhóm tự viết hai baseline không dùng học sâu để làm mốc so sánh.

Baseline thứ nhất dùng luật: tra từ điển cảm xúc để tìm từ ý kiến, rồi lần theo năm quan hệ ngữ pháp để tìm khía cạnh. Giả thuyết là vài quan hệ ngữ pháp trực tiếp đã đủ. Nó không cần dữ liệu huấn luyện, nhưng chỉ trích được ý kiến dài một từ.

Baseline thứ hai dùng CRF để đánh dấu khía cạnh và ý kiến, sau đó hai mô hình hồi quy logistic ghép cặp và gán cảm xúc. Giả thuyết là đặc trưng thủ công đủ để học biên và cách ghép cặp. Điểm yếu là lỗi cộng dồn qua ba bước.

Với mỗi phương pháp, nhóm đều nêu giả thuyết đứng sau nó, và cuối bài sẽ đối chiếu lại với kết quả.

## Trang 4 (người 1). GTS (0:50)

Đầu tiên là GTS. Ý tưởng là lập một cái lưới từ nhân từ như hình bên phải. Ô trên đường chéo cho biết một từ thuộc khía cạnh hay ý kiến. Ô ngoài đường chéo cho biết hai từ đó có tạo thành bộ ba không và cảm xúc là gì. Trong hình, "battery life" được đánh dấu là khía cạnh, "long" là ý kiến, và các ô giao nhau mang nhãn tích cực.

Giả thuyết của GTS là gộp cả ba việc vào một lần gán nhãn thì tránh được lỗi cộng dồn. Điểm yếu là mỗi ô chỉ nhìn một cặp từ, nên với cụm nhiều từ, mọi ô liên quan phải đúng thì mới ra đúng bộ ba.

Hai bản BiLSTM và BERT dùng cùng một cách gán nhãn, nên chênh lệch giữa chúng cho biết BERT đóng góp bao nhiêu.

## Trang 5 (người 1). EMC-GCN (1:10)

EMC-GCN vẫn gán nhãn trên lưới nhưng bổ sung hai thứ.

Thứ nhất, thay vì sáu nhãn, mô hình dùng mười loại quan hệ giữa hai từ, có nhãn riêng cho từ đầu và từ bên trong của một cụm. Mỗi loại quan hệ tạo thành một đồ thị, và mạng tích chập đồ thị lan truyền thông tin trên từng đồ thị đó.

Thứ hai, mô hình đưa thêm bốn loại tri thức ngôn ngữ vào lưới: quan hệ phụ thuộc, từ loại, khoảng cách trên cây cú pháp và khoảng cách vị trí.

Giả thuyết là cú pháp và từ loại giúp nối đúng khía cạnh với ý kiến, nhất là khi hai bên ở xa nhau, hoặc khi một khía cạnh đi với nhiều ý kiến.

Ưu điểm là nhanh nhất trong các mô hình BERT, khoảng 7,6 mili giây một câu. Hạn chế là phải phân tích cú pháp trước khi suy luận, và mô hình vẫn quyết định theo từng cặp từ.

## Trang 6 (người 1). Span-ASTE (1:00)

Span-ASTE đi theo hướng khác: quyết định trên cả cụm từ thay vì từng từ.

Mô hình liệt kê mọi cụm dài tối đa tám từ, rồi phân loại mỗi cụm là khía cạnh, ý kiến hay không hợp lệ. Vì số cặp cụm tăng rất nhanh theo độ dài câu, mô hình cắt tỉa, chỉ giữ lại những ứng viên có điểm cao nhất. Cuối cùng, từng cặp khía cạnh và ý kiến còn lại được phân loại thành tích cực, tiêu cực, trung tính hoặc không hợp lệ.

Giả thuyết là quyết định trên cả cụm sẽ cho biên chính xác hơn, và cảm xúc nhất quán hơn với cụm nhiều từ.

Hạn chế là cụm nào bị loại ở bước cắt tỉa thì mất hẳn, không có cách lấy lại.

## Trang 7 (người 1). MvP (1:10)

Phương pháp cuối cùng là MvP, theo hướng sinh văn bản. Mô hình T5 đọc câu rồi viết thẳng ra chuỗi bộ ba, như ví dụ trên màn hình: A là "battery life", O là "long", S là "great".

Điểm đặc biệt là ý tưởng nhiều góc nhìn. Thứ tự viết các phần tử, chẳng hạn khía cạnh trước hay ý kiến trước, được coi là một góc nhìn. Khi suy luận, mô hình sinh năm lần theo năm thứ tự khác nhau rồi bỏ phiếu: bộ ba nào xuất hiện ở quá nửa số góc nhìn thì được giữ. Ngoài ra, việc sinh có ràng buộc, mô hình chỉ được viết ra những từ có trong câu.

Giả thuyết gồm hai ý: mô hình sinh huấn luyện sẵn hiểu ngữ nghĩa tốt hơn, và mỗi thứ tự mắc lỗi theo một kiểu khác nhau, nên bỏ phiếu loại được các lỗi lẻ.

Hạn chế là chậm vì phải sinh năm lượt, số tham số gấp đôi các mô hình BERT, và đầu ra là văn bản, không gắn với vị trí trong câu.

Đó là bảy phương pháp của nhóm. Phần kết quả xin mời bạn em trình bày tiếp.

## Trang 8 (người 2). Kết quả F1 (1:15)

Em xin tiếp tục với phần kết quả. Cả năm mô hình học sâu đều chạy bằng mã nguồn của tác giả với tham số mặc định, trên bốn tập, mỗi tập hai seed, tổng cộng 40 lần huấn luyện. Mọi kết quả được chấm bằng một script chung của nhóm.

Nhìn vào bảng, MvP đứng đầu cả bốn tập với F1 trung bình 69,6. Ở tập nào thì cả hai lần chạy của MvP cũng cao hơn cả hai lần chạy của mọi mô hình khác.

Thứ hạng theo trung bình là MvP, Span-ASTE, EMC-GCN, GTS-BERT, GTS-BiLSTM, CRF, rồi luật.

Tuy nhiên vì chỉ có hai seed, nhóm thận trọng khi so các mô hình gần nhau. Span-ASTE chỉ cao hơn EMC-GCN ở cả hai lần chạy trên hai tập, 14res và 15res. Ở các tập còn lại, điểm của hai mô hình xen vào nhau, nên chưa nói được mô hình nào tốt hơn.

Một điểm thú vị là baseline CRF ngang với GTS-BiLSTM trên tập laptop.

## Trang 9 (người 2). Chi phí suy luận (1:00)

Chất lượng cao thì phải trả giá bằng tốc độ. Nhóm chạy lại cả 40 checkpoint trên cùng một loại GPU là Tesla T4 để đo.

Trong biểu đồ, trục ngang là thời gian xử lý một câu theo thang log, trục dọc là F1. MvP nằm riêng ở góc trên bên phải: tốt nhất nhưng cũng chậm nhất, gần 600 mili giây một câu. So với EMC-GCN, MvP hơn 5,7 điểm F1 nhưng chậm hơn 78 lần. So với Span-ASTE, hơn 3,8 điểm nhưng chậm hơn 19 lần.

EMC-GCN nhanh hơn GTS-BERT gần bốn lần dù cùng dùng BERT. Span-ASTE dùng ít bộ nhớ GPU nhất trong nhóm BERT. Còn GTS-BiLSTM nhỏ hơn các mô hình BERT khoảng 34 lần mà vẫn hơn CRF 3 điểm.

Lưu ý là các số này đo trên dữ liệu đã tiền xử lý, số của EMC-GCN chưa tính thời gian phân tích cú pháp.

## Trang 10 (người 2). So sánh với số công bố (1:00)

Mục tiêu đầu tiên của nhóm là dựng lại kết quả của các paper. Bảng này ghi chênh lệch giữa F1 của nhóm và số trong paper.

Mọi ô đều lệch dưới 2 điểm, và thứ hạng giữa các mô hình giống với thứ hạng trong paper, nên nhóm coi là đã dựng lại được.

MvP, Span-ASTE và hai bản GTS lệch theo cả hai chiều, có tập cao hơn, có tập thấp hơn, với độ lớn cỡ dao động giữa hai seed.

Riêng EMC-GCN thấp hơn số công bố ở cả bốn tập, từ 0,9 đến 1,9 điểm. Vì lệch cùng một chiều nên khó coi là ngẫu nhiên, và nhóm chưa xác định được nguyên nhân.

Điều kiện của nhóm khác paper ở ba điểm: nhóm chạy 2 seed trong khi paper chạy 5, thư viện mới hơn, và nhóm chấm bằng script chung so trên văn bản.

## Trang 11 (người 2). Phân tích lỗi (1:25)

Để hiểu vì sao mô hình này hơn mô hình kia, nhóm phân loại từng bộ ba đáp án mà mô hình không dự đoán đúng vào bốn loại: sai biên, sai cặp, sai cảm xúc, và bỏ sót hoàn toàn. Biểu đồ gộp cả bốn tập test.

Thứ nhất, phần màu xám là bỏ sót, và đây là yếu tố quan trọng: luật bỏ sót hơn 1200 bộ ba, GTS-BERT khoảng 500, MvP chỉ còn khoảng 350.

Thứ hai, cùng một cách gán nhãn, đổi từ GloVe sang BERT làm số bỏ sót giảm 44 phần trăm. Tức là lợi ích chính của BERT là tìm ra nhiều bộ ba hơn.

Thứ ba, Span-ASTE sai biên ít nhất, chỉ bằng một nửa GTS-BERT, đúng với thiết kế xét cả cụm. Nhưng số bỏ sót vẫn ngang GTS-BERT, và sai cảm xúc nhiều nhất.

Thứ tư, EMC-GCN bỏ sót ít hơn GTS-BERT, đổi lại dự đoán thừa nhiều nhất trong các mô hình BERT. Mô hình nối được nhiều cặp hơn, kể cả cặp sai.

Cuối cùng, MvP ít lỗi nhất về tổng thể, nhưng sai cặp nhiều gấp 2,5 lần các mô hình khác. Khi câu có nhiều khía cạnh và nhiều ý kiến, mô hình sinh thường không viết đủ mọi tổ hợp.

## Trang 12 (người 2). Đối chiếu giả thuyết và kết luận (1:30)

Quay lại các giả thuyết ban đầu.

Luật: không đủ, 81 phần trăm số bộ ba bị lỡ là do bỏ sót. CRF: đúng một phần, hơn luật 10 điểm nhưng dự đoán thừa nhiều nhất. GTS: đúng một phần, bản BiLSTM chỉ hơn CRF 3 điểm, còn BERT thêm 6,5 điểm. EMC-GCN: phù hợp một phần, hơn GTS-BERT 4,9 điểm ở những câu có quan hệ một nhiều. Span-ASTE: đúng về biên. MvP: đúng về tổng thể, nhưng nhóm chưa tách riêng được đóng góp của bước bỏ phiếu.

Từ đó nhóm rút ra bốn kết luận.

Một, nhóm dựng lại được năm mô hình của bốn paper, mọi kết quả lệch dưới 2 điểm F1.

Hai, MvP tốt nhất trên cả bốn tập nhưng chậm hơn EMC-GCN 78 lần, còn Span-ASTE sai biên ít nhất. Chọn mô hình nào tùy vào việc cần chất lượng, tốc độ hay biên chính xác.

Ba, thứ hạng có xu hướng đi theo mô hình nền: không có mô hình huấn luyện sẵn, rồi BERT, rồi T5. Còn cách đóng khung bài toán thể hiện rõ hơn ở kiểu lỗi.

Bốn, ý kiến nhiều từ, cặp ở xa nhau và nhãn trung tính vẫn khó với mọi mô hình. Khi chạy thẳng trên bộ dữ liệu khác miền là DMASTE, cả ba mô hình được thử chỉ còn 20 đến 27 điểm F1.

Hạn chế chính là mỗi cấu hình chỉ có 2 seed, nên nhiều cặp mô hình chưa phân biệt được.

## Trang 13 (người 2). Phân chia công việc (0:10)

Phân công của nhóm như trên màn hình, mỗi bạn phụ trách một mô hình. Phần trình bày của nhóm em đến đây là hết, chúng em cảm ơn cô và các bạn đã lắng nghe.
