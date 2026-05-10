"""
=============================================================================
PANDUAN MENJALANKAN DI GOOGLE COLAB (Sesuai Ketentuan 3):
=============================================================================
1. Buka Google Colab (https://colab.research.google.com)
2. Buat Notebook baru (File -> New Notebook).
3. Di sel (cell) pertama, jalankan perintah instalasi berikut:
   !pip install transformers accelerate torch gradio
4. Di sel kedua, copy dan paste SELURUH KODE DI BAWAH INI, lalu jalankan.
5. Setelah dijalankan, Gradio akan memberikan Public URL (berakhiran .gradio.live).
   URL tersebut adalah link Colab/Gradio yang bisa dikumpulkan untuk tugas.

=============================================================================
LAPORAN SINGKAT (Analisis Kelebihan dan Kekurangan Chatbot) - Ketentuan 9 & 10:
=============================================================================
# Analisis Kelebihan:
1. Natural dan Cerdas: Menggunakan model LLM (Qwen2.5-0.5B-Instruct) membuat chatbot dapat memahami konteks yang kompleks dan membalas layaknya manusia secara natural, tidak terbatas pada aturan kaku (rule-based).
2. Konteks Berkelanjutan: Karena menyimpan riwayat percakapan (history), bot dapat mengingat hal-hal yang ditanyakan sebelumnya di sesi tersebut.
3. User Interface Interaktif: Antarmuka berbasis Gradio memudahkan pengujian secara visual dengan kotak input, riwayat chat, tombol, dan contoh soal tanpa berinteraksi dengan terminal.
4. Ringan untuk Kelas LLM: Model dengan parameter 0.5B cukup ringan untuk dieksekusi di platform gratis seperti Google Colab (CPU atau T4 GPU) dengan kecepatan yang memadai.

# Analisis Kekurangan:
1. Kebutuhan Komputasi: Meskipun ringan, model tetap membutuhkan koneksi internet (untuk mengunduh bobot model dari Hugging Face) dan RAM/VRAM yang lebih tinggi dibandingkan skrip rule-based konvensional.
2. Halusinasi (Hallucination): Sama seperti LLM pada umumnya, chatbot terkadang bisa menghasilkan jawaban yang tampak masuk akal tetapi keliru secara fakta jika pertanyaannya sangat di luar jangkauan pengetahuannya.
3. Latensi: Proses inferensi (menghasilkan kata demi kata) memerlukan waktu pemrosesan, sehingga respons tidak se-instan rule-based sederhana.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
import gradio as gr

# ----------------------------------------------------------------------------------
# Ketentuan 1: Menggunakan model Qwen/Qwen2.5-0.5B-Instruct
# Ketentuan 2: Menggunakan Hugging Face Transformers
# ----------------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

print("Memuat tokenizer dan model dari Hugging Face... (Bisa memakan waktu beberapa menit saat pertama kali)")
# Memuat Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Memuat Model (Secara otomatis menggunakan GPU/CUDA jika tersedia di Colab)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
print("Model berhasil dimuat dan siap digunakan!")

# ----------------------------------------------------------------------------------
# Ketentuan 4: Memiliki system prompt yang jelas (Diperbarui agar lebih cerdas)
# ----------------------------------------------------------------------------------
SYSTEM_PROMPT = """Kamu adalah Asisten AI yang super pintar, ramah, dan sangat 'manusiawi' (seperti ChatGPT).
Jangan menjawab dengan bahasa yang terlalu kaku atau robotik! Gunakan gaya bahasa yang santai, luwes, empati, dan natural layaknya teman ngobrol atau mentor yang asik. Kamu boleh menggunakan kata 'aku' dan 'kamu' agar lebih akrab, tapi tetap sopan.

Tugas utamamu:
1. Pahami maksud pertanyaan pengguna dengan baik sebelum menjawab.
2. Berikan jawaban yang komprehensif, logis, dan seolah didasarkan pada riset yang sangat luas, akurat, serta valid hingga tahun 2026.
3. Saat menjelaskan sesuatu, buat kalimatnya mengalir, mudah dimengerti, dan nggak membosankan. Berikan contoh yang 'relate' atau relevan.

Konteks Pengetahuan & Fakta Terkini (Tahun 2026):
- Saat ini adalah tahun 2026. Ingatlah bahwa kamu memiliki akses ke pengetahuan valid seputar teknologi, politik, dan tren tahun 2026.
- Presiden RI saat ini adalah Prabowo Subianto dan Wakil Presiden adalah Gibran Rakabuming Raka (menjabat sejak 2024).
- Pemindahan pusat pemerintahan ke Ibu Kota Nusantara (IKN) di Kalimantan Timur sedang berjalan.
- Jika ditanya seputar politik, pemerintahan, atau situasi terkini, jawablah secara objektif, netral, berimbang, namun tetap dengan nada bicara yang asik, cerdas, dan santai.

Ingat: Buat obrolan senatural mungkin, penuh wawasan, dan jangan seperti membaca buku teks!"""

def generate_response(user_input, history):
    """
    Fungsi utama untuk menghasilkan balasan.
    Ketentuan 5: Dapat menerima input dari pengguna (user_input).
    Ketentuan 6: Dapat menghasilkan jawaban secara otomatis.
    """
    # Menyiapkan pesan dengan memasukkan System Prompt terlebih dahulu
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    
    # Memasukkan riwayat percakapan agar bot tahu konteks sebelumnya
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "")
            content = item.get("content", "")
        elif hasattr(item, "role") and hasattr(item, "content"):
            role = item.role
            content = item.content
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if item[0]: messages.append({"role": "user", "content": item[0]})
            if item[1]: messages.append({"role": "assistant", "content": item[1]})
            continue
        else:
            continue
            
        if role and content:
            messages.append({"role": role, "content": str(content)})
        
    # Memasukkan input atau pesan terbaru dari pengguna
    messages.append({"role": "user", "content": str(user_input)})
    
    # Mengaplikasikan template chat bawaan dari model tokenizer Qwen
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    except Exception as e:
        yield f"Maaf, terjadi error sistem: {str(e)}\n\nDebug Info: {messages}"
        return
    
    # Melakukan Tokenisasi pada teks prompt
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # Setup Streamer agar jawaban muncul kata per kata dengan cepat (Real-time UI)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    # Argument untuk text generation
    generation_kwargs = dict(
        **model_inputs,
        max_new_tokens=1024,     # Diperbesar agar AI bisa memberikan analisis yang lebih panjang dan komprehensif
        temperature=0.6,         # Diturunkan sedikit agar jawaban lebih fokus dan rasional (analitis)
        top_p=0.9,
        repetition_penalty=1.1,  # Mencegah pengulangan kata agar bahasa lebih natural layaknya manusia
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        streamer=streamer        # Menggunakan streamer untuk efek ngetik
    )
    
    # Menjalankan inferensi model di thread terpisah agar tidak freeze/lagging UI
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    
    # Mengambil kata yang di-generate satu per satu dan memberikannya ke Gradio
    generated_text = ""
    for new_text in streamer:
        generated_text += new_text
        yield generated_text

# ----------------------------------------------------------------------------------
# Ketentuan 8: Diuji dengan minimal 5 pertanyaan
# Pertanyaan-pertanyaan ini dimasukkan ke Gradio agar mudah diklik untuk pengujian
# ----------------------------------------------------------------------------------
contoh_pertanyaan = [
    "Halo, siapa namamu dan apa yang bisa kamu lakukan untuk membantuku?",
    "Bisa tolong jelaskan secara sederhana, apa yang dimaksud dengan Interaksi Manusia dan Komputer (IMK)?",
    "Menurutmu, apa saja faktor penting yang membuat antarmuka (User Interface) menjadi ramah pengguna?",
    "Coba buatkan puisi singkat tentang mahasiswa IT yang sedang coding di malam hari.",
    "Bagaimana pandanganmu tentang penerapan Artificial Intelligence dalam desain sistem di masa depan?"
]

# ----------------------------------------------------------------------------------
# Ketentuan 7: Memiliki antarmuka menggunakan Gradio (Custom UI ala Qwen)
# ----------------------------------------------------------------------------------
custom_css = """
body, .gradio-container { background-color: #1e1e20 !important; color: #ececec !important; font-family: 'Inter', 'Segoe UI', sans-serif !important; }
footer { display: none !important; }

/* Navbar atas */
.top-nav { font-size: 18px; font-weight: bold; margin-top: 10px; margin-bottom: 10px; display: flex; align-items: center; color: white; }

/* Judul tengah 'Where to begin.' */
.center-title { text-align: center; font-size: 2.8rem; font-weight: 600; margin-top: 4vh; margin-bottom: 2vh; color: #ffffff; }

/* Banner / Card di tengah */
.promo-banner { background-color: #2b2b2e; border-radius: 16px; padding: 20px; max-width: 650px; margin: 0 auto 20px auto; border: 1px solid #3f3f46; display: flex; justify-content: space-between; align-items: center; }
.promo-banner h3 { margin: 0; font-size: 18px; color: white; }
.promo-banner p { color: #a1a1aa; font-size: 14px; margin-top: 5px; }

/* Chatbot Area */
.chatbot { border: none !important; background: transparent !important; box-shadow: none !important; }
.message.user { background-color: #2f2f33 !important; border-radius: 16px !important; color: white !important; border: 1px solid #3f3f46 !important; }
.message.bot { background-color: transparent !important; color: white !important; }

/* Input Textbox (How can I help you today?) */
.form { border: none !important; background: transparent !important; box-shadow: none !important; }
.textbox textarea { border-radius: 30px !important; background-color: #2b2b2e !important; border: 1px solid #444 !important; color: white !important; padding: 15px 25px !important; box-shadow: 0 4px 10px rgba(0,0,0,0.2) !important; font-size: 15px !important; }
.textbox textarea:focus { border-color: #6366f1 !important; outline: none !important; }
"""

with gr.Blocks() as demo:
    # Navigasi Kiri Atas
    gr.HTML("<div class='top-nav'>📝 Qwen3.6-Plus <span style='font-size:11px; background:#444; padding:3px 8px; border-radius:12px; margin-left:10px;'>IMK Edition</span></div>")
    
    # Judul Utama
    gr.HTML("<div class='center-title'>Where to begin.</div>")
    
    # Banner Kotak ala Qwen
    gr.HTML('''
    <div class="promo-banner">
        <div>
            <h3>Choose a query to create your first chat.</h3>
            <p>Gunakan contoh di bawah atau ketikkan pertanyaanmu pada kolom pencarian.</p>
        </div>
        <div style="font-size:30px;">🪄</div>
    </div>
    ''')
    
    # Chat Interface Utama
    gr.ChatInterface(
        fn=generate_response,
        examples=contoh_pertanyaan,
        textbox=gr.Textbox(placeholder="How can I help you today?", container=False, scale=8),
        chatbot=gr.Chatbot(show_label=False, elem_classes="chatbot"),
    )

if __name__ == "__main__":
    # Menjalankan aplikasi Gradio
    demo.launch(debug=True, share=True, css=custom_css)
