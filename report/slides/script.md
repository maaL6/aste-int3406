# Lời thuyết trình

Tổng thời gian: 13 phút cho 13 trang, hai người nói.

Độ dài được tính theo tốc độ nói của tiếng Việt: khoảng 5,2 âm tiết mỗi giây khi đọc liền mạch (số đo trong các nghiên cứu so sánh tốc độ nói giữa các ngôn ngữ của Pellegrino và cộng sự, 2011; Coupé và cộng sự, 2019), tức khoảng 310 âm tiết mỗi phút. Trừ thời gian lấy hơi, chỉ vào hình và chuyển trang, bản này viết theo mức khoảng 290 âm tiết mỗi phút, tổng cộng khoảng 3800 âm tiết. Số và tên viết tắt được đếm theo cách đọc thành tiếng.

**Người 1** trình bày bài toán và các phương pháp (trang 1 đến 7, 6 phút 35 giây). **Người 2** trình bày kết quả, phân tích và kết luận (trang 8 đến 13, 6 phút 25 giây).

| Trang | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
|---|---|---|---|---|
| 1 | Người 1 | Tiêu đề | 0:10 | 0:10 |
| 2 | Người 1 | Bài toán và dữ liệu | 1:05 | 1:15 |
| 3 | Người 1 | Bốn hướng tiếp cận | 1:30 | 2:45 |
| 4 | Người 1 | GTS | 0:50 | 3:35 |
| 5 | Người 1 | EMC-GCN | 1:05 | 4:40 |
| 6 | Người 1 | Span-ASTE | 0:50 | 5:30 |
| 7 | Người 1 | MvP | 1:05 | 6:35 |
| 8 | Người 2 | Kết quả F1 | 1:15 | 7:50 |
| 9 | Người 2 | Chi phí suy luận | 1:05 | 8:55 |
| 10 | Người 2 | So sánh với số công bố | 1:00 | 9:55 |
| 11 | Người 2 | Phân tích lỗi | 1:25 | 11:20 |
| 12 | Người 2 | Đối chiếu giả thuyết và kết luận | 1:30 | 12:50 |
| 13 | Người 2 | Phân chia công việc | 0:10 | 13:00 |

---

## Trang 1 (người 1). Tiêu đề (0:10)

Chúng em xin chào cô và các bạn. Hôm nay nhóm em trình bày đề tài so sánh các phương pháp trích xuất bộ ba khía cạnh, ý kiến, cảm xúc, tên tiếng Anh là Aspect Sentiment Triplet Extraction, gọi tắt là ASTE.

## Trang 2 (người 1). Bài toán và dữ liệu (1:05)

Trước hết em xin nói về bài toán. Phân tích cảm xúc thông thường chỉ cho biết cả câu đánh giá là khen hay chê. ASTE đi sâu hơn và trả lời ba câu hỏi cùng một lúc: người viết đang nói về khía cạnh nào của sản phẩm, họ dùng từ ngữ nào để nhận xét, và cảm xúc của nhận xét đó là tích cực, tiêu cực hay trung tính.

Về mặt hình thức, đầu vào là một câu, đầu ra là một tập các bộ ba. Mỗi bộ ba gồm một cụm từ chỉ khía cạnh, một cụm từ chỉ ý kiến, cả hai đều nằm trong câu, và một nhãn cảm xúc.

Trong ví dụ trên màn hình, lấy từ tập laptop, từ "strong" là ý kiến cho cả hai khía cạnh là "build" và "durability". Vì vậy đáp án có hai bộ ba, đều mang cảm xúc tích cực. Ví dụ này cũng cho thấy một ý kiến có thể đi với nhiều khía cạnh, và ngược lại.

Cái khó của bài toán là mô hình phải làm đúng ba việc đồng thời. Một là tìm đúng biên, tức là cụm từ bắt đầu và kết thúc ở đâu. Hai là ghép đúng khía cạnh nào đi với ý kiến nào. Ba là gán đúng cảm xúc. Chỉ cần sai một trong ba thì cả bộ ba bị tính là sai.

Về dữ liệu, nhóm dùng bộ ASTE-Data-V2, là bộ dữ liệu chuẩn mà cả ba paper chính đều báo cáo kết quả. Bộ này gồm bốn tập bằng tiếng Anh: một tập về laptop và ba tập về nhà hàng, mỗi tập chỉ có khoảng sáu trăm đến một nghìn ba trăm câu huấn luyện. Độ đo là precision, recall và F1 tính trên tập test.

## Trang 3 (người 1). Bốn hướng tiếp cận (1:30)

Bài toán này đã được giải theo nhiều hướng khác nhau. Nhóm chọn bảy phương pháp, xếp thành bốn hướng như trong bảng.

Ba paper chính của nhóm được in đậm, mỗi paper đại diện cho một hướng học sâu. EMC-GCN, công bố ở ACL 2022, thuộc hướng gán nhãn trên lưới. Span-ASTE, ACL 2021, thuộc hướng trích xuất theo span, tức là theo cả cụm từ. Còn MvP, ACL 2023, thuộc hướng sinh văn bản. Cả ba đều có mã nguồn chính thức. Ngoài ra nhóm chạy thêm GTS, là mô hình đời trước của hướng gán nhãn lưới, với hai bản: một bản dùng GloVe và BiLSTM, một bản dùng BERT.

Cột cuối của bảng là mô hình nền. Các bạn để ý là ba mô hình ở giữa cùng dùng BERT-base, còn MvP dùng T5-base, lớn gấp đôi. Chi tiết này sẽ quan trọng khi nhóm giải thích kết quả.

Bên cạnh đó, nhóm tự viết hai baseline không dùng học sâu để làm mốc so sánh.

Baseline thứ nhất dùng luật và không cần huấn luyện. Nó tra từ điển cảm xúc của Hu và Liu để tìm từ ý kiến, sau đó lần theo năm quan hệ ngữ pháp trên cây phụ thuộc để tìm danh từ mà từ đó nói tới. Ví dụ với câu "The screen is great", từ "great" có trong từ điển và "screen" là chủ ngữ của nó, nên luật trích ra bộ ba screen, great, tích cực. Giả thuyết ở đây là phần lớn bộ ba được nối bằng vài quan hệ ngữ pháp trực tiếp nên không cần học. Điểm yếu là luật chỉ trích được ý kiến dài một từ.

Baseline thứ hai học từ dữ liệu nhưng không dùng mạng nơ-ron. Nó gồm ba mô hình nhỏ chạy nối tiếp: một mô hình CRF đánh dấu khía cạnh và ý kiến, rồi hai mô hình hồi quy logistic lần lượt ghép cặp và gán cảm xúc. Giả thuyết là đặc trưng thủ công như từ loại và quan hệ ngữ pháp đã đủ để học biên và cách ghép cặp. Điểm yếu là lỗi cộng dồn: bước trước sai thì bước sau không sửa được.

Với mỗi phương pháp, nhóm đều nêu giả thuyết đứng sau nó, và cuối bài sẽ đối chiếu từng giả thuyết với kết quả.

## Trang 4 (người 1). GTS (0:50)

Bây giờ em đi vào từng mô hình học sâu, bắt đầu với GTS.

Ý tưởng của GTS là lập một cái lưới từ nhân từ, như hình bên phải với câu "battery life is long". Mỗi ô của lưới nhận một trong sáu nhãn. Các ô trên đường chéo cho biết một từ thuộc khía cạnh hay thuộc ý kiến: ở đây "battery" và "life" mang nhãn A, còn "long" mang nhãn O. Các ô ngoài đường chéo cho biết hai từ đó có thuộc cùng một bộ ba không, và nếu có thì cảm xúc là gì: ô giao giữa "battery", "life" với "long" mang nhãn tích cực. Khi giải mã, các từ liền nhau trên đường chéo được gộp lại thành cụm, và ta thu được bộ ba battery life, long, tích cực.

Giả thuyết của GTS là gộp cả ba việc vào một lần gán nhãn thì tránh được lỗi cộng dồn của cách làm nhiều bước như CRF.

Ưu điểm là đơn giản và nhanh: bản BiLSTM chỉ mất hơn 1 mili giây cho một câu. Hạn chế là mỗi ô chỉ nhìn một cặp từ. Với cụm nhiều từ, mọi ô liên quan đều phải đúng thì mới giải mã ra đúng bộ ba.

Hai bản BiLSTM và BERT dùng cùng một cách gán nhãn, nên chênh lệch giữa chúng cho nhóm biết riêng BERT đóng góp bao nhiêu.

## Trang 5 (người 1). EMC-GCN (1:05)

Mô hình thứ hai là EMC-GCN. Nó vẫn gán nhãn trên lưới như GTS, nhưng bổ sung ba thứ.

Thứ nhất là bộ nhãn. Thay vì sáu nhãn, EMC-GCN dùng mười loại quan hệ giữa hai từ. Ngoài ba nhãn cảm xúc, nó có nhãn riêng cho từ đầu và từ bên trong của khía cạnh, và tương tự cho ý kiến. Nhờ vậy mô hình tách được hai cụm nằm sát nhau.

Thứ hai là kiến trúc. Với mỗi cặp từ, mô hình dự đoán xác suất của mười loại quan hệ này. Mỗi loại quan hệ tạo thành một đồ thị trên các từ của câu, và một mạng tích chập đồ thị nhiều kênh lan truyền thông tin trên từng đồ thị đó. Đây là lý do tên mô hình có chữ multi-channel GCN.

Thứ ba là tri thức ngôn ngữ. Mô hình đưa thêm bốn loại đặc trưng vào lưới: quan hệ phụ thuộc giữa hai từ, tổ hợp từ loại, khoảng cách trên cây cú pháp, và khoảng cách vị trí trong câu. Cuối cùng có một bước tinh chỉnh, dùng kết quả trích khía cạnh và ý kiến để sửa lại nhãn của từng cặp.

Giả thuyết của paper là cú pháp và từ loại giúp nối đúng khía cạnh với ý kiến, nhất là trong hai trường hợp khó: khi hai bên ở xa nhau trong câu, và khi một khía cạnh đi với nhiều ý kiến.

Ưu điểm là đây là mô hình nhanh nhất trong nhóm dùng BERT, khoảng 7,6 mili giây một câu. Hạn chế là phải chạy bộ phân tích cú pháp trước khi suy luận, và về bản chất mô hình vẫn quyết định theo từng cặp từ chứ chưa nhìn cả cụm.

## Trang 6 (người 1). Span-ASTE (0:50)

Mô hình thứ ba là Span-ASTE, và nó đi theo một hướng khác hẳn: quyết định trên cả cụm từ thay vì trên từng từ.

Mô hình làm bốn bước. Bước một, liệt kê mọi cụm từ liên tiếp trong câu, dài tối đa tám từ. Mỗi cụm được biểu diễn bằng từ đầu, từ cuối và độ rộng của nó. Bước hai, phân loại từng cụm là khía cạnh, là ý kiến, hay không hợp lệ. Bước ba là cắt tỉa. Vì số cặp cụm tăng theo bình phương độ dài câu, mô hình không thể xét hết, nên chỉ giữ lại những ứng viên khía cạnh và những ứng viên ý kiến có điểm cao nhất. Bước bốn, ghép từng cặp khía cạnh và ý kiến còn lại, rồi phân loại cặp đó là tích cực, tiêu cực, trung tính, hoặc không phải một bộ ba.

Giả thuyết của paper là khi quyết định trên cả cụm, biên của cụm sẽ chính xác hơn, và cảm xúc sẽ nhất quán hơn với những cụm nhiều từ. Lý do là ở các mô hình lưới, mỗi từ trong cụm được gán nhãn riêng nên có thể mâu thuẫn nhau, còn ở đây biên của cụm là một quyết định duy nhất.

Hạn chế nằm ở bước cắt tỉa: cụm nào bị loại sớm thì mất hẳn, các bước sau không có cách nào lấy lại. Ngoài ra mã gốc huấn luyện với batch bằng 1.

## Trang 7 (người 1). MvP (1:05)

Phương pháp cuối cùng là MvP, viết tắt của Multi-view Prompting, thuộc hướng sinh văn bản.

Thay vì gán nhãn hay phân loại, mô hình T5 đọc câu rồi viết thẳng ra một chuỗi văn bản chứa các bộ ba. Như ví dụ trên màn hình: A là "battery life", O là "long", S là "great". Cảm xúc cũng được viết bằng từ: tích cực là great, tiêu cực là bad, trung tính là ok.

Điểm mới của paper là ý tưởng nhiều góc nhìn. Thứ tự viết các phần tử, chẳng hạn khía cạnh trước rồi đến ý kiến, hay ý kiến trước rồi đến khía cạnh, được coi là một góc nhìn. Mô hình được huấn luyện với nhiều thứ tự như vậy. Khi suy luận, nó sinh năm lần theo năm thứ tự khác nhau, rồi bỏ phiếu: bộ ba nào xuất hiện ở quá nửa số góc nhìn, tức là ít nhất ba trên năm, thì được giữ lại. Ngoài ra việc sinh có ràng buộc: mô hình chỉ được viết ra những từ có trong câu đầu vào, nên không bịa ra từ mới.

Giả thuyết gồm hai ý. Một là mô hình sinh đã được huấn luyện sẵn trên rất nhiều văn bản nên hiểu ngữ nghĩa tốt hơn. Hai là mỗi thứ tự sinh mắc lỗi theo một kiểu khác nhau, nên bỏ phiếu sẽ loại được những lỗi chỉ xuất hiện lẻ tẻ.

Ưu điểm là không cần thiết kế bộ nhãn hay bước cắt tỉa. Hạn chế là chậm vì phải sinh năm lượt cho mỗi câu, số tham số là 223 triệu, gấp đôi các mô hình BERT, và đầu ra là văn bản nên không gắn với vị trí cụ thể trong câu.

Đó là bảy phương pháp của nhóm. Phần kết quả xin mời bạn em trình bày tiếp.

## Trang 8 (người 2). Kết quả F1 (1:15)

Em xin tiếp tục với phần kết quả.

Về cách làm, cả năm mô hình học sâu đều chạy bằng mã nguồn của tác giả với tham số mặc định. Mỗi mô hình chạy trên bốn tập, mỗi tập hai seed, tổng cộng là 40 lần huấn luyện. Nhóm không dùng tập test để chọn checkpoint. Mọi con số trong bảng được chấm bằng một script chung do nhóm viết, không lấy số do từng kho mã in ra, để bảy phương pháp được so trên cùng một thước đo. Mỗi ô là trung bình của hai seed, số nhỏ bên cạnh là một nửa khoảng cách giữa hai seed.

Nhìn vào bảng, MvP đứng đầu cả bốn tập, với F1 trung bình là 69,6. Hơn nữa, ở tập nào thì cả hai lần chạy của MvP cũng cao hơn cả hai lần chạy của mọi mô hình khác, nên kết luận này khá chắc.

Thứ hạng theo F1 trung bình là MvP, Span-ASTE, EMC-GCN, GTS-BERT, GTS-BiLSTM, CRF, và cuối cùng là luật với 42,6.

Tuy nhiên, vì chỉ có hai seed nên nhóm thận trọng khi so các mô hình gần nhau. Nhóm chỉ nói A cao hơn B trên một tập khi cả hai lần chạy của A đều cao hơn cả hai lần chạy của B. Theo cách đó, Span-ASTE chỉ cao hơn EMC-GCN trên hai tập là 14res và 15res, còn EMC-GCN chỉ cao hơn GTS-BERT trên 14lap và 15res. Ở các tập còn lại, điểm của hai mô hình xen vào nhau, nên chưa nói được mô hình nào tốt hơn.

Một điểm thú vị nữa là baseline CRF, chỉ có khoảng mười đến hai mươi nghìn tham số, lại ngang với GTS-BiLSTM trên tập laptop.

## Trang 9 (người 2). Chi phí suy luận (1:05)

Chất lượng cao hơn thì phải trả giá bằng tốc độ. Để so sánh công bằng, nhóm chạy lại cả 40 checkpoint trên cùng một loại GPU là Tesla T4, mỗi checkpoint ba lượt rồi lấy trung vị. Kết quả dự đoán của lần chạy lại trùng khớp hoàn toàn với lần huấn luyện.

Trong biểu đồ bên trái, trục ngang là thời gian xử lý một câu, vẽ theo thang log, còn trục dọc là F1 trung bình. Mô hình lý tưởng sẽ nằm ở góc trên bên trái. MvP nằm riêng ở góc trên bên phải: tốt nhất nhưng cũng chậm nhất, gần 600 mili giây cho một câu, vì mỗi câu phải sinh năm lượt.

Cụ thể, so với EMC-GCN, MvP hơn 5,7 điểm F1 nhưng chậm hơn 78 lần. So với Span-ASTE, MvP hơn 3,8 điểm nhưng chậm hơn 19 lần.

Trong nhóm dùng BERT, EMC-GCN nhanh hơn GTS-BERT gần bốn lần dù cùng mô hình nền. Span-ASTE dùng ít bộ nhớ GPU nhất, chỉ 844 megabyte. Còn GTS-BiLSTM chỉ có 3,3 triệu tham số, nhỏ hơn các mô hình BERT khoảng 34 lần, mà vẫn hơn CRF 3 điểm.

Em xin lưu ý là các số này đo trên dữ liệu đã tiền xử lý. Số của EMC-GCN chưa tính thời gian phân tích cú pháp, còn Span-ASTE được đo với batch bằng 1, nên chênh lệch giữa hai mô hình này không chỉ do kiến trúc.

## Trang 10 (người 2). So sánh với số công bố (1:00)

Mục tiêu đầu tiên của nhóm là dựng lại kết quả của các paper, nên trang này so số của nhóm với số công bố. Bảng ghi F1 của nhóm trừ đi F1 trong paper trên từng tập, cột bên phải là số gốc của paper.

Kết quả là mọi ô đều lệch dưới 2 điểm, và thứ hạng giữa các mô hình giống với thứ hạng trong các paper. Vì vậy nhóm coi là đã dựng lại được cả năm mô hình.

Nhìn kỹ hơn thì có hai kiểu lệch. MvP, Span-ASTE và hai bản GTS lệch theo cả hai chiều, có tập cao hơn, có tập thấp hơn paper. Độ lớn của mức lệch này tương đương với dao động giữa hai seed của chính nhóm: chẳng hạn hai seed của GTS-BERT trên 14res đã cách nhau 3,7 điểm.

Riêng EMC-GCN thì khác: nó thấp hơn số công bố ở cả bốn tập, từ 0,9 đến 1,9 điểm. Vì lệch cùng một chiều nên khó coi đây chỉ là dao động ngẫu nhiên, và nhóm chưa xác định được nguyên nhân.

Điều kiện của nhóm khác với paper ở ba điểm. Nhóm chỉ chạy 2 seed, trong khi các paper báo cáo trung bình 5 seed. Thư viện PyTorch và Transformers của nhóm mới hơn nhiều. Và nhóm chấm bằng script chung, so khớp trên văn bản. Một chú ý nhỏ là số công bố của GTS trên bộ V2 được lấy từ paper Span-ASTE, vì paper gốc của GTS dùng bộ dữ liệu khác.

## Trang 11 (người 2). Phân tích lỗi (1:25)

Chỉ nhìn F1 thì chưa biết vì sao mô hình này hơn mô hình kia. Vì vậy nhóm viết một công cụ phân tích lỗi. Với mỗi bộ ba trong đáp án mà mô hình không dự đoán đúng, công cụ xếp nó vào một trong bốn loại. Sai biên là đúng vị trí nhưng cụm từ thừa hoặc thiếu từ. Sai cặp là có cả khía cạnh lẫn ý kiến nhưng không ghép với nhau. Sai cảm xúc là đúng cặp nhưng sai nhãn. Và bỏ sót là không có dự đoán nào tương ứng. Biểu đồ gộp cả bốn tập test, tổng cộng 2534 bộ ba.

Em có năm nhận xét.

Thứ nhất, phần màu xám là bỏ sót, và đây là loại lỗi lớn nhất ở mọi phương pháp. Luật bỏ sót hơn 1200 bộ ba, GTS-BERT khoảng 500, MvP chỉ còn khoảng 350. Mô hình càng mạnh thì càng ít bỏ sót.

Thứ hai, so hai bản GTS: cùng một cách gán nhãn, đổi từ GloVe sang BERT làm số bỏ sót giảm 44 phần trăm, và recall tăng 12 điểm. Tức là lợi ích chính của BERT là giúp mô hình tìm ra nhiều bộ ba hơn.

Thứ ba, Span-ASTE sai biên ít nhất, chỉ 137 lỗi, bằng một nửa GTS-BERT. Điều này đúng với thiết kế xét cả cụm. Nhưng số bỏ sót vẫn ngang GTS-BERT, và số lỗi sai cảm xúc là nhiều nhất.

Thứ tư, EMC-GCN bỏ sót ít hơn GTS-BERT, nhưng đổi lại số dự đoán thừa là nhiều nhất trong các mô hình BERT. Ví dụ với câu "great price, free shipping", mô hình giữ đủ hai bộ ba đúng, nhưng thêm cả hai cặp sai là price với free và shipping với great. Nghĩa là mô hình nối được nhiều cặp hơn, kể cả cặp sai.

Thứ năm, MvP ít lỗi nhất về tổng thể, nhưng số lỗi sai cặp cao gấp 2,5 lần các mô hình khác. Khi câu có nhiều khía cạnh và nhiều ý kiến, mô hình sinh thường không viết ra đủ mọi tổ hợp. Có một câu trong tập test mà đáp án có sáu bộ ba, MvP chỉ sinh ra ba.

## Trang 12 (người 2). Đối chiếu giả thuyết và kết luận (1:30)

Bây giờ em quay lại các giả thuyết đã nêu ở đầu bài.

Với luật, giả thuyết là vài quan hệ cú pháp đã đủ. Kết quả là không đủ: 81 phần trăm số bộ ba bị lỡ là do bỏ sót, và với ý kiến nhiều từ thì F1 bằng 0.

Với CRF, giả thuyết đúng một phần: nó hơn luật 10 điểm, nhưng có số dự đoán thừa nhiều nhất.

Với GTS, gán nhãn một bước cũng chỉ đúng một phần: bản BiLSTM chỉ hơn CRF 3 điểm, trong khi đổi sang BERT thêm được 6,5 điểm.

Với EMC-GCN, kết quả phù hợp một phần: ở những câu có quan hệ một nhiều, nó hơn GTS-BERT 4,9 điểm.

Với Span-ASTE, giả thuyết đúng về biên, nhưng bỏ sót và sai cảm xúc còn nhiều.

Với MvP, giả thuyết đúng về tổng thể, nhưng nhóm chưa tách riêng được đóng góp của bước bỏ phiếu.

Từ đó nhóm rút ra bốn kết luận.

Một, nhóm đã dựng lại được năm mô hình của bốn paper, mọi kết quả lệch dưới 2 điểm F1 so với số công bố.

Hai, MvP tốt nhất trên cả bốn tập nhưng chậm hơn EMC-GCN 78 lần, còn Span-ASTE sai biên ít nhất. Nên chọn mô hình nào là tùy vào việc ta cần chất lượng, cần tốc độ, hay cần biên chính xác.

Ba, thứ hạng có xu hướng đi theo mô hình nền: nhóm không có mô hình huấn luyện sẵn đứng cuối, tiếp theo là nhóm BERT, rồi đến T5. Ba mô hình BERT chỉ chênh nhau 3,8 điểm, nhỏ hơn mức 6,5 điểm mà riêng BERT mang lại. Còn cách đóng khung bài toán thì thể hiện rõ hơn ở kiểu lỗi, như em vừa trình bày.

Bốn, có ba trường hợp vẫn khó với mọi mô hình: ý kiến nhiều từ, khía cạnh và ý kiến ở xa nhau, và nhãn trung tính. Ngoài ra, khi chạy thẳng các mô hình trên DMASTE, một bộ dữ liệu thuộc miền khác, cả ba mô hình được thử chỉ còn 20 đến 27 điểm F1.

Hạn chế chính của nhóm là mỗi cấu hình chỉ có 2 seed, nên nhiều cặp mô hình chưa phân biệt được, và nhóm không dò lại tham số.

## Trang 13 (người 2). Phân chia công việc (0:10)

Phân công của nhóm như trên màn hình, mỗi bạn phụ trách một mô hình và một phần việc chung. Phần trình bày của nhóm em đến đây là hết, chúng em cảm ơn cô và các bạn đã lắng nghe.
