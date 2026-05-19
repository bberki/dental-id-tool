import os
import json
import gradio as gr
import pandas as pd
import numpy as np

from engine.dental_preprocessing import DentalImagePreprocessor
from engine.dental_feature_extractor import DentalFeatureExtractor
from engine.dental_matcher import DentalMatcher
from database.dental_database import DentalDatabase
from engine.identity_mapper import DentalIdentityMapper

config = {
    'model_type': 'resnet50',
    'threshold': 0.70,
    'top_k': 5
}

print("Sistem başlatılıyor: Modüller yükleniyor...")
preprocessor = DentalImagePreprocessor()
extractor = DentalFeatureExtractor(model_type=config['model_type'], use_gpu=False)
matcher = DentalMatcher(threshold=config['threshold'], top_k=config['top_k'])
mapper = DentalIdentityMapper()

def dental_kimlik_tespiti(image_path):
    if image_path is None:
        return None, None, None, "Lütfen bir radyografi görüntüsü yükleyiniz.", []
    
    try:
        processed_img = preprocessor.preprocess(image_path)
        feature_vector = extractor.extract_features(processed_img)
        gradcam_img = extractor.generate_gradcam(processed_img)
        
        db = DentalDatabase()
        distances, indices, id_map = db.search(feature_vector, top_k=config['top_k'])
        
        if len(id_map) == 0:
            db.close()
            return gradcam_img, None, None, "Hata: Veritabanında kayıt bulunamadı.", []
            
        matched_records = {}
        if len(indices[0]) > 0:
            valid_indices = [int(idx) for idx in indices[0] if idx != -1]
            if valid_indices:
                placeholders = ','.join('?' for _ in valid_indices)
                db.cursor.execute(f"SELECT id, image_path, metadata FROM records WHERE id IN ({placeholders})", valid_indices)
                for row in db.cursor.fetchall():
                    rec_id, img_path, meta_str = row
                    meta = json.loads(meta_str) if meta_str else {}
                    matched_records[rec_id] = {
                        "image_path": img_path,
                        "original_file": meta.get("original_file", "Bilinmiyor")
                    }
                    
        matches = matcher.evaluate_matches(distances, indices, id_map)
        db.close()
        
        sonuc_listesi = []
        gallery_images = []
        state_image_paths = []
        
        for match, faiss_idx in zip(matches, indices[0]):
            if faiss_idx == -1:
                continue
                
            rec_info = matched_records.get(int(faiss_idx), {})
            orig_file = rec_info.get("original_file", "Bilinmiyor")
            img_path = rec_info.get("image_path", None)
            
            gercek_kimlik = mapper.get_person_by_image(orig_file)
            
            # Tablodan Hasta Kimliği alanı kaldırılmıştır
            sonuc_listesi.append({
                "Sıra": str(match.rank),
                "Dosya Adı": orig_file,
                "Benzerlik (%)": f"%{match.similarity_score * 100:.2f}",
                "Güven Seviyesi": match.confidence_level
            })
            
            if img_path and os.path.exists(img_path):
                gallery_images.append((img_path, f"Sıra {match.rank}"))
                state_image_paths.append(img_path)
            else:
                state_image_paths.append(None)
            
        df_sonuc = pd.DataFrame(sonuc_listesi)
        
        if matches[0].similarity_score >= config['threshold']:
            durum_mesaji = "Eşleşme tamamlandı. Tablodaki kayıtlara tıklayarak detayları inceleyebilirsiniz."
        else:
            durum_mesaji = "Uyarı: Güvenilirlik eşiğinin altında eşleşme. Uzman incelemesi gereklidir."
            
        return gradcam_img, df_sonuc, gallery_images, durum_mesaji, state_image_paths
        
    except Exception as e:
        return None, None, None, f"İşlem sırasında hata oluştu: {str(e)}", []

def tablo_satir_secildi(evt: gr.SelectData, state_paths):
    if not state_paths or evt.index[0] >= len(state_paths):
        return None
    return state_paths[evt.index[0]]

with gr.Blocks(theme=gr.themes.Soft(), title="Dental Biyometrik Sistem") as app:
    current_matches_state = gr.State([])
    
    gr.HTML("""
    <div style="text-align: center; max-width: 800px; margin: 0 auto;">
        <h2>Dental Biyometrik Kimlik Tespit Sistemi</h2>
        <p><i>Adli Radyografi Analizi ve Vektörel Eşleştirme Paneli</i></p>
    </div>
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Radyografi Yükleme Paneli")
            input_img = gr.Image(type="filepath", label="Kimliği Belirsiz Radyografi Görüntüsü")
            submit_btn = gr.Button("Veritabanında Sorgula", variant="primary")
            
        with gr.Column(scale=1):
            gr.Markdown("### 2. Grad-CAM Odak Analizi")
            output_img = gr.Image(label="Model Aktivasyon Haritası")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 3. Eşleştirme Sonuçları (Top-5)")
            status_output = gr.Markdown(value="Sistemi kullanmak için bir görüntü yükleyiniz.")
            results_table = gr.Dataframe(
                headers=["Sıra", "Dosya Adı", "Benzerlik (%)", "Güven Seviyesi"],
                interactive=False
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 4. Seçilen Kaydın İncelenmesi")
            selected_viewer = gr.Image(label="Tablodan seçilen adaya ait veritabanı kaydı", height=400)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 5. Veritabanı Doğrulama Galerisi")
            gallery_output = gr.Gallery(
                label="Eşleşen Adayların Veritabanı Görüntüleri",
                show_label=False,
                columns=[5],
                rows=[1],
                object_fit="contain",
                height="auto"
            )

    submit_btn.click(
        fn=dental_kimlik_tespiti,
        inputs=[input_img],
        outputs=[output_img, results_table, gallery_output, status_output, current_matches_state]
    )

    results_table.select(
        fn=tablo_satir_secildi,
        inputs=[current_matches_state],
        outputs=[selected_viewer]
    )

if __name__ == "__main__":
    print("Arayüz başlatılıyor...")
    app.launch(share=False, server_port=7860, inbrowser=True)