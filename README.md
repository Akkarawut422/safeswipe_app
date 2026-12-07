# SafeSwipe: ระบบตรวจจับบัตรเครดิตโกงด้วย Autoencoder

โครงงานปลายภาค รายวิชา CS461 Neural Networks and Deep Learning ภาคเรียนที่ 1/2569

SafeSwipe ตรวจจับธุรกรรมบัตรเครดิตโกงด้วยแนวคิด Anomaly Detection โมเดลหลักคือ Autoencoder ที่เทรนด้วยธุรกรรมปกติเท่านั้น ใช้ Reconstruction Error เป็นคะแนนความผิดปกติ และเลือก Threshold จากต้นทุนรวมต่ำสุด เปรียบเทียบกับ Logistic Regression, Random Forest และ Isolation Forest โครงงานมีเว็บแอปต้นแบบ (FastAPI) สำหรับอัปโหลด CSV ปรับ Threshold และดูรายการที่น่าสงสัย



## สมาชิก

กลุ่ม: SafeSwipe

| Akkarawut Uwichien | 1660703065 |
| Suphannee SurinTha | 1660701135 |

## ไฟล์ใน repository

| ไฟล์ | หน้าที่ |
|---|---|
| `app.py` | เว็บเซิร์ฟเวอร์ FastAPI และ endpoint ของ API |
| `service.py` | `SafeSwipeEngine`: โหลดข้อมูล แบ่ง 60/20/20 ปรับสเกล คำนวณคะแนน หา Threshold |
| `models.py` | โมเดลทั้ง 4 ตัว (Autoencoder, Logistic Regression, Random Forest, Isolation Forest) |
| `static/index.html` | หน้าเว็บ |
| `tune_experiment.py` | ทดลองปรับจูน Autoencoder (SGD เทียบ Adam, L2, Early Stopping) |
| `tuning_results.csv`, `loss_comparison.png` | ผลลัพธ์จาก `tune_experiment.py` |
| `baseline_lr.py` | Logistic Regression baseline แบบแบ่งข้อมูลตามเวลา |
| `creditcard_synthetic.csv` | ข้อมูลสมมติสำหรับสาธิตแอป (ไม่ใช่ข้อมูลจริง) |
| `requirements.txt` | รายการไลบรารี |
| `.gitignore` | ไฟล์ที่ไม่ขึ้น repo (`creditcard.csv`, `test_20_percent.csv`, `.venv/` ฯลฯ) |

## ข้อมูล

ใช้ชุดข้อมูล **Credit Card Fraud Detection** (284,807 ธุรกรรม โกง 492 รายการ)
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

ไฟล์ `creditcard.csv` **ไม่ได้อยู่ใน repository นี้** (ไฟล์ใหญ่และอยู่ใน `.gitignore`) ต้องดาวน์โหลดเองจาก Kaggle แล้ววางไว้ในโฟลเดอร์หลักของโปรเจกต์ (ระดับเดียวกับ `app.py`)

ถ้าไม่มี `creditcard.csv` เว็บแอปจะใช้ `creditcard_synthetic.csv` แทน ซึ่งเป็นข้อมูลสมมติไว้สาธิตการทำงานเท่านั้น ตัวเลขผลลัพธ์ในรายงานมาจากข้อมูลจริง

## การติดตั้ง

ต้องมี Python 3.12 (ทดสอบสำเร็จบน 3.12 ส่วนบน Python 3.15 พบ error ตอน import scikit-learn)

Windows (PowerShell)

```
git clone https://github.com/Akkarawut422/safeswipe_app.git
cd safeswipe_app
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux

```
git clone https://github.com/Akkarawut422/safeswipe_app.git
cd safeswipe_app
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

ถ้าจะรัน `tune_experiment.py` ต้องติดตั้ง `matplotlib` เพิ่มด้วย (ไม่มีใน `requirements.txt`): `pip install matplotlib` (บน Windows ใช้ `.venv\Scripts\python.exe -m pip install matplotlib`)

## วิธีรันเว็บแอป

Windows

```
.venv\Scripts\python.exe -m uvicorn app:app --reload
```

macOS / Linux

```
uvicorn app:app --reload
```

แล้วเปิดเบราว์เซอร์ที่ http://127.0.0.1:8000

ขั้นตอนใช้งานโดยสรุป

1. อัปโหลดไฟล์ CSV ของธุรกรรม (หรือใช้ข้อมูลตัวอย่างในแอป)
2. เลือกโมเดลและกดเทรน (เมื่อเปิดแอป ระบบเทรนเฉพาะ Logistic Regression ไว้ก่อน โมเดลอื่นรวมถึง Autoencoder เทรนเมื่อกดเทรน)
3. เลื่อน Threshold เพื่อดูรายการที่น่าสงสัย ต้นทุนรวม และเงินที่ป้องกันได้
4. ส่งออกรายการที่น่าสงสัยเป็นไฟล์ CSV

ข้อควรรู้

- ตอนเปิดแอปจะสร้างไฟล์ `test_20_percent.csv` (ชุดทดสอบ 20%) ในโฟลเดอร์โปรเจกต์ ซึ่งอยู่ใน `.gitignore`
- ผลวิเคราะห์เก็บในหน่วยความจำของเซิร์ฟเวอร์ (สูงสุด 10 session) ปิดเซิร์ฟเวอร์แล้วผลจะหาย

## วิธีรันการทดลอง

ต้องมี `creditcard.csv` ในโฟลเดอร์หลักก่อน

**ทดลองปรับจูน Autoencoder**

```
.venv\Scripts\python.exe tune_experiment.py
```

ได้ `tuning_results.csv` และ `loss_comparison.png` (เขียนทับไฟล์เดิมใน repo) โปรดทราบว่าแถว "Final Tuned" ในไฟล์ผลลัพธ์ค้นหา Threshold เฉพาะช่วงเปอร์เซ็นไทล์ 90–99.9 (บังคับให้ต้องแจ้งเตือนเสมอ) จึงไม่ควรใช้เป็นผลสรุปเรื่องต้นทุนเทียบกับกรณีไม่มีระบบ

**Logistic Regression baseline (แบ่งข้อมูลตามเวลา)**

```
.venv\Scripts\python.exe baseline_lr.py --data creditcard.csv --fp-cost 175
```

ค่าเริ่มต้นของ `--data` คือ `data/creditcard.csv` จึงต้องระบุ `--data creditcard.csv` ถ้าไฟล์อยู่ในโฟลเดอร์หลัก ผลบันทึกที่ `reports/baseline_lr_val.json`

## สรุปผลหลักในรายงาน

ชุด Test 56,962 ธุรกรรม (โกง 98 รายการ) ต้นทุนกรณีไม่มีระบบ 10,644.93 ยูโร ตารางแสดง % ที่ลดต้นทุนได้เมื่อเทียบกับไม่มีระบบ ที่ค่าตรวจสอบต่อการแจ้งเตือนผิด (FP) 4 ค่า ซึ่งเป็นค่าสมมติ

| โมเดล | PR-AUC (Test) | FP = 5 | FP = 25 | FP = 50 | FP = 175 |
|---|---|---|---|---|---|
| Logistic Regression | 0.710 | 77.4% | 55.8% | 34.0% | 21.1% |
| Random Forest | 0.827 | 77.1% | 54.2% | 43.8% | 38.0% |
| Isolation Forest | 0.154 | 45.5% | 0% | 0% | 0% |
| Autoencoder (app) | 0.258 | 62.5% | 0% | 0% | 0% |
| Autoencoder (tuned) | 0.270 | 66.4% | 17.3% | 0% | 0% |

0% หมายถึง Threshold ที่ต้นทุนต่ำสุดบน Validation คือไม่แจ้งเตือนเลย ตัวเลขในตารางนี้มาจากสคริปต์ประเมินที่ใช้เขียนรายงานซึ่งไม่ได้รวมอยู่ใน repo นี้ รายละเอียดและการวิเคราะห์อยู่ในรายงาน บทที่ 5 และ 6

