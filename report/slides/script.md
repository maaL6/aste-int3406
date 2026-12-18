# Lời thuyết trình

Thời lượng mục tiêu: **9 phút 30 giây cho 13 trang**, hai người nói; dành **30 giây dự phòng** để chuyển trang, đổi người và ngắt ý trong giới hạn 10 phút.

**Người 1:** trang 1–7, 4 phút 45 giây. **Người 2:** trang 8–13, 4 phút 45 giây. Mốc dưới đây tính từ lúc bắt đầu, chưa cộng thời gian dự phòng.

Khi tập, mở slide và bấm giờ cùng lời nói. Đến ví dụ hoặc biểu đồ thì dừng một nhịp để chỉ vào phần đang giải thích. Các bảng chỉ cần nói những điểm được nhắc trong script, không đọc hết số liệu. Có thể đổi cách xưng hô và từ nối cho quen miệng, miễn giữ đúng ý.

| Trang | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
|---|---|---|---|---|
| 1 | Người 1 | Tiêu đề | 0:10 | 0:10 |
| 2 | Người 1 | Bài toán và dữ liệu | 0:50 | 1:00 |
| 3 | Người 1 | Bốn hướng tiếp cận | 0:55 | 1:55 |
| 4 | Người 1 | GTS | 0:40 | 2:35 |
| 5 | Người 1 | EMC-GCN | 0:45 | 3:20 |
| 6 | Người 1 | Span-ASTE | 0:40 | 4:00 |
| 7 | Người 1 | MvP | 0:45 | 4:45 |
| 8 | Người 2 | Kết quả F1 | 1:00 | 5:45 |
| 9 | Người 2 | Chi phí suy luận | 0:50 | 6:35 |
| 10 | Người 2 | So sánh với số công bố | 0:45 | 7:20 |
| 11 | Người 2 | Phân tích lỗi | 1:05 | 8:25 |
| 12 | Người 2 | Đối chiếu giả thuyết và kết luận | 0:55 | 9:20 |
| 13 | Người 2 | Phân chia công việc | 0:10 | 9:30 |

---

## Trang 1 (người 1). Tiêu đề (0:10)

Em chào cô và các bạn. Hôm nay nhóm em trình bày phần so sánh các phương pháp trích xuất bộ ba khía cạnh, ý kiến và cảm xúc, gọi tắt là ASTE.

## Trang 2 (người 1). Bài toán và dữ liệu (0:50)

Với bài toán này, mình cần biết người viết đang nhận xét về cái gì, nhận xét bằng từ nào, và đó là khen, chê hay trung tính. Đầu vào là một câu, còn đầu ra là các bộ ba chứa ba thông tin đó.

Chẳng hạn trong câu trên slide, từ “strong” nhận xét cho cả “build” và “durability”. Vì thế câu này có hai bộ ba, đều là tích cực.

Khó ở chỗ mô hình phải tìm đúng cả cụm từ, ghép đúng khía cạnh với ý kiến, rồi gán đúng cảm xúc. Chỉ cần sai một phần thì bộ ba đó đã bị tính sai.

Nhóm em dùng ASTE-Data-V2, gồm một tập laptop và ba tập nhà hàng, đều bằng tiếng Anh. Mỗi tập có khoảng sáu trăm đến một nghìn ba trăm câu huấn luyện. Kết quả được chấm bằng precision, recall và F1 vi mô trên tập test.

## Trang 3 (người 1). Bốn hướng tiếp cận (0:55)

Để so sánh, nhóm chọn bảy phương pháp, chia thành bốn hướng như trong bảng.

Ba paper chính là EMC-GCN, Span-ASTE và MvP. Nhóm chạy thêm hai bản GTS để so sánh với mô hình lưới đời trước. Có một điểm cần để ý ở cột cuối: ba mô hình dùng BERT-base, còn MvP dùng T5-base, có số tham số gần gấp đôi.

Ngoài ra, nhóm tự viết hai baseline. Cách đầu tiên dùng từ điển cảm xúc và năm quan hệ cú pháp để tìm bộ ba, không cần huấn luyện. Nhóm muốn xem chỉ dùng những luật này thì làm được đến đâu. Tuy nhiên, luật chỉ tìm được ý kiến dài một từ.

Cách thứ hai dùng CRF tìm cụm từ, rồi dùng hồi quy logistic để ghép cặp và gán cảm xúc. Cách này học được từ dữ liệu, nhưng bước đầu sai thì các bước sau khó sửa lại.

Tiếp theo em sẽ nói rõ hơn về các mô hình học sâu.

## Trang 4 (người 1). GTS (0:40)

Đầu tiên là GTS. Mô hình tạo một lưới, với mỗi hàng và mỗi cột ứng với một từ trong câu.

Nhìn vào hình bên phải, trên đường chéo, “battery” và “life” được đánh dấu là khía cạnh, còn “long” là ý kiến. Những ô nối hai bên mang nhãn tích cực. Từ đó mô hình ghép ra bộ ba “battery life”, “long”, tích cực.

Ý tưởng là học chung ba việc trên cùng một lưới để giảm lỗi truyền từ bước này sang bước khác. Các ô cũng trao đổi thông tin qua vài vòng suy luận.

Bản BiLSTM chạy khá nhanh, khoảng một mili giây mỗi câu. Nhưng với cụm nhiều từ, nhãn giữa các ô vẫn có thể không thống nhất.

## Trang 5 (người 1). EMC-GCN (0:45)

EMC-GCN cũng dùng lưới như GTS, nhưng đưa thêm thông tin về quan hệ giữa các từ.

Mô hình dùng mười loại quan hệ, trong đó có nhãn phân biệt từ đầu và từ bên trong cụm. Sau đó, mạng tích chập đồ thị đa kênh truyền thông tin theo các quan hệ này. Mô hình còn dùng thêm cú pháp, từ loại và khoảng cách, rồi tinh chỉnh lại nhãn của từng cặp.

Lý do đưa cú pháp vào là vì khía cạnh và ý kiến không phải lúc nào cũng đứng gần nhau. Có khi một khía cạnh còn đi với nhiều ý kiến. Nhóm muốn xem thông tin này có giúp ghép cặp tốt hơn không.

Trong kết quả đo, EMC-GCN nhanh nhất trong nhóm BERT, khoảng 7,6 mili giây mỗi câu. Số này chưa tính thời gian phân tích cú pháp.

## Trang 6 (người 1). Span-ASTE (0:40)

Sang Span-ASTE, mô hình xét cả cụm từ, gọi là span.

Trước hết, mô hình liệt kê các cụm liên tiếp dài tối đa tám từ. Mỗi cụm được biểu diễn bằng từ đầu, từ cuối và độ rộng. Mô hình chấm điểm, giữ lại các cụm có khả năng là khía cạnh hoặc ý kiến, rồi ghép chúng để dự đoán cảm xúc.

Cách làm này xuất phát từ ý tưởng: nếu xét cả cụm ngay từ đầu thì sẽ dễ tìm đúng biên hơn, nhất là với cụm nhiều từ.

Đổi lại, mô hình phải loại bớt ứng viên để giảm số cặp cần xét. Nếu một cụm đúng bị loại ở đây thì bước sau không lấy lại được. Mã gốc cũng huấn luyện với batch bằng một.

## Trang 7 (người 1). MvP (0:45)

Còn MvP dùng T5 để viết ra luôn các bộ ba, như chuỗi trên slide. Phần cảm xúc được viết bằng ba từ quy ước là great, bad và ok.

Điểm khác ở đây là cùng một bộ ba, mô hình sẽ viết theo nhiều thứ tự. Khi dự đoán, nó sinh theo năm thứ tự rồi bỏ phiếu: bộ ba xuất hiện ít nhất ba lần thì được giữ lại.

Phần khía cạnh và ý kiến được ràng buộc theo từ trong câu. Ngoài ra, chuỗi sinh còn có ký hiệu đánh dấu và từ cảm xúc quy ước.

Nhóm kỳ vọng T5 hiểu câu tốt, còn bỏ phiếu giúp lọc bớt lỗi. Nhưng mô hình khá lớn và phải sinh năm lượt nên tốn thời gian. Phần kết quả cụ thể, em xin chuyển cho bạn trình bày tiếp.

## Trang 8 (người 2). Kết quả F1 (1:00)

Em xin tiếp tục với kết quả của nhóm.

Năm mô hình học sâu được chạy bằng mã nguồn tác giả và cấu hình mặc định. Mỗi mô hình chạy trên bốn tập, mỗi tập hai seed, tổng cộng 40 lần huấn luyện. Nhóm không dùng tập test để chọn checkpoint và chấm tất cả bằng cùng một script.

Trong bảng, điểm của các mô hình học sâu là trung bình hai lần chạy. Phần cộng trừ bên cạnh là nửa chênh lệch giữa hai lần, chứ không phải khoảng tin cậy.

MvP cao nhất trên cả bốn tập, F1 trung bình là 69,6. Ở từng tập, cả hai lần chạy của MvP đều cao hơn tất cả lần chạy của các mô hình khác.

Sau MvP lần lượt là Span-ASTE, EMC-GCN và hai bản GTS. Tuy nhiên, với những mô hình điểm gần nhau thì nhóm chưa kết luận chắc. Chẳng hạn, Span-ASTE chỉ có cả hai lần chạy vượt EMC-GCN trên hai tập là 14res và 15res. Muốn kết luận về ý nghĩa thống kê thì cần thêm seed.

Một điểm nữa là trên tập laptop, CRF đạt điểm gần GTS-BiLSTM dù nhỏ hơn nhiều.

## Trang 9 (người 2). Chi phí suy luận (0:50)

Về tốc độ, nhóm đo lại 40 checkpoint trên Tesla T4, mỗi checkpoint ba lượt rồi lấy trung vị.

Ở biểu đồ này, càng lên trên thì F1 càng cao, càng sang trái thì chạy càng nhanh. MvP nằm phía trên bên phải: điểm cao nhất nhưng cũng chậm nhất, gần 600 mili giây mỗi câu.

So với EMC-GCN, MvP hơn 5,7 điểm F1 nhưng mất thời gian gấp 78 lần. So với Span-ASTE thì hơn 3,8 điểm và mất thời gian gấp 19 lần.

Trong ba mô hình BERT, EMC-GCN nhanh nhất, còn Span-ASTE dùng ít bộ nhớ GPU nhất, khoảng 844 megabyte.

Có một lưu ý khi đọc bảng này: dữ liệu đã được tiền xử lý. EMC-GCN chưa tính phân tích cú pháp, còn Span-ASTE đo với batch một và có tính cả đọc câu, ghi kết quả. Vì thế chênh lệch còn phụ thuộc cách chạy.

## Trang 10 (người 2). So sánh với số công bố (0:45)

Nhóm cũng so kết quả chạy lại với số trong paper. Bảng này lấy điểm của nhóm trừ điểm công bố, nên số âm là thấp hơn, số dương là cao hơn.

Tất cả đều lệch dưới hai điểm F1, và thứ hạng theo điểm trung bình vẫn giữ nguyên. Như vậy, nhóm đã chạy lại được mức kết quả khá gần với công bố.

MvP, Span-ASTE và GTS có tập tăng, có tập giảm. Riêng EMC-GCN thấp hơn ở cả bốn tập, từ khoảng 0,9 đến 1,9 điểm. Nhóm hiện chưa xác định được nguyên nhân.

Các lần chạy còn khác nhau về số seed, phiên bản thư viện và cách chấm. Riêng số GTS trên bộ V2 được lấy từ paper Span-ASTE, vì paper GTS gốc dùng bộ dữ liệu khác.

## Trang 11 (người 2). Phân tích lỗi (1:05)

Để xem các mô hình còn sai ở đâu, nhóm chia những bộ ba chưa dự đoán đúng thành bốn loại như chú giải: bỏ sót, sai biên, sai cảm xúc và sai cặp. Sai cặp là tìm được khía cạnh và ý kiến nhưng không nối đúng với nhau.

Biểu đồ gộp bốn tập test, có 2534 bộ ba đáp án. Với mô hình học sâu, số lỗi là trung bình hai seed.

Phần màu xám là bỏ sót, cũng là loại lỗi nhiều nhất. So hai bản GTS, khi chuyển sang BERT, số bỏ sót giảm 44 phần trăm và recall tăng khoảng 12 điểm.

Span-ASTE có ít lỗi biên nhất, 137 lỗi, bằng khoảng nửa GTS-BERT. Kết quả này phù hợp với cách xét cả cụm. Tuy vậy, số bỏ sót vẫn gần GTS-BERT và sai cảm xúc còn nhiều.

EMC-GCN bỏ sót ít hơn, nhưng lại dự đoán thừa nhiều nhất trong nhóm BERT. Phần dự đoán thừa được đếm riêng, không nằm trong biểu đồ.

MvP ít lỗi tổng thể nhất nhưng có 57 lỗi sai cặp, khoảng 2,5 lần nhóm BERT. Có thể việc đầu ra không gắn vị trí góp phần vào lỗi này, nhưng nhóm chưa có kiểm chứng riêng.

## Trang 12 (người 2). Đối chiếu giả thuyết và kết luận (0:55)

Quay lại các giả thuyết ban đầu, kết quả cho thấy luật và đặc trưng thủ công vẫn còn hạn chế. Với GTS, đổi sang BERT giúp cải thiện rõ. EMC-GCN có kết quả phù hợp một phần với kỳ vọng về cú pháp, còn Span-ASTE đúng là ít sai biên hơn.

MvP đạt điểm cao nhất, nhưng nhóm chưa làm thí nghiệm tách riêng T5 và bước bỏ phiếu, nên chưa biết mỗi phần đóng góp bao nhiêu.

Qua phần so sánh này, nhóm thấy việc chọn mô hình còn tùy yêu cầu. Nếu ưu tiên F1 thì MvP tốt nhất trong các lần chạy; nếu cần nhanh thì có EMC-GCN trong nhóm BERT; còn Span-ASTE có lợi thế về biên cụm từ.

Nhóm đã chạy lại được năm mô hình, đều lệch dưới hai điểm so với công bố. Tuy nhiên, nhóm mới chạy hai seed và chưa dò tham số. Khi thử sang dữ liệu khác miền là DMASTE, ba mô hình được thử cũng chỉ còn khoảng 20 đến 27 điểm F1.

## Trang 13 (người 2). Phân chia công việc (0:10)

Đây là phần phân công của nhóm. Mỗi bạn phụ trách một mô hình và một phần việc chung. Phần trình bày của nhóm em đến đây là hết. Em cảm ơn cô và các bạn.
