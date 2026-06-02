import os
import sys
import cv2
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.resnet50 import preprocess_input

# Proje kök dizinini sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor

def generate_scorecam_standalone(model, img_rgb, max_channels=32):
    """
    Ana koda dokunmadan çalışan bağımsız Score-CAM (Maskeleme) fonksiyonu.
    """
    img_batch = np.expand_dims(img_rgb, axis=0)
    img_preprocessed = preprocess_input(img_batch.astype(np.float32))
    
    # 1. Modelin son konvolüsyon katmanını bul
    try:
        last_conv_layer = model.get_layer('conv5_block3_out')
    except ValueError:
        print("Hata: Modelde 'conv5_block3_out' katmanı bulunamadı.")
        return img_rgb
        
    cam_model = Model(inputs=model.inputs, outputs=[last_conv_layer.output, model.output])
    conv_outputs, _ = cam_model.predict(img_preprocessed, verbose=0)
    conv_outputs = conv_outputs[0] # (13, 25, 2048) boyutlarında
    
    # 2. En aktif özellikleri seç (İşlemi hızlandırmak için)
    channel_means = np.mean(conv_outputs, axis=(0, 1))
    top_channel_indices = np.argsort(channel_means)[-max_channels:]
    
    masked_images = []
    
    # 3. Maskeleri oluştur
    for i in top_channel_indices:
        smap = conv_outputs[:, :, i]
        smap = cv2.resize(smap, (img_rgb.shape[1], img_rgb.shape[0]))
        
        # Normalize et
        smap_min, smap_max = smap.min(), smap.max()
        if smap_max - smap_min > 1e-5:
            smap = (smap - smap_min) / (smap_max - smap_min)
        else:
            smap = np.zeros_like(smap)
            
        # Orijinal resmi maskele
        masked_img = img_preprocessed[0] * smap[..., np.newaxis]
        masked_images.append(masked_img)
        
    masked_images = np.array(masked_images)
    
    # 4. Maskelenmiş resimleri modele sor
    scores = []
    batch_size = 8
    
    print(f"   ► {max_channels} farklı anatomik maske test ediliyor...")
    for i in range(0, max_channels, batch_size):
        batch = masked_images[i:i+batch_size]
        preds = model.predict(batch, verbose=0)
        # Vektörün karesel büyüklüğünü skor olarak al (Dişleri bulunca vektör ne kadar güçlü?)
        batch_scores = np.sum(np.square(preds), axis=1) 
        scores.extend(batch_scores)
        
    scores = np.array(scores)
    scores = np.exp(scores - np.max(scores)) / np.sum(np.exp(scores - np.max(scores)))
    
    # 5. Haritayı oluştur
    heatmap = np.zeros_like(conv_outputs[:, :, 0])
    for idx, c_idx in enumerate(top_channel_indices):
        heatmap += scores[idx] * conv_outputs[:, :, c_idx]
        
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap = heatmap / np.max(heatmap)
        
    # 6. Renklendir ve Orijinal Resmin Üstüne Ekle
    heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap_rgb = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_rgb, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(img_rgb, 0.6, heatmap_colored, 0.4, 0)
    
    return superimposed_img

def main():
    print("=" * 60)
    print("🧪 BAĞIMSIZ SCORE-CAM TESTİ BAŞLATILIYOR")
    print("=" * 60)
    
    # Eğitilmiş Modeli Yükle
    model_path = os.path.join(base_dir, 'models', 'dental_resnet50_finetuned.h5')
    if not os.path.exists(model_path):
        model_path = os.path.join(base_dir, 'models', 'dental_resnet50_base.h5')
        print("⚠️ Eğitilmiş model bulunamadı, Base Model ile test edilecek.")
    else:
        print("🧠 Dental-Net (Fine-Tuned) Modeli yüklendi.")
        
    model = load_model(model_path)
    preprocessor = DentalImagePreprocessor()
    
    # Test Resmini Bul
    image_dir = os.path.join(base_dir, "data", "images")
    test_images = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    
    if not test_images:
        print("❌ Hata: data/images klasöründe resim bulunamadı.")
        return
        
    img_path = test_images[0]
    print(f"📷 İşlenen Görüntü: {os.path.basename(img_path)}")
    
    # Ön İşleme
    processed_img = preprocessor.preprocess(img_path)
    if len(processed_img.shape) == 2:
        processed_rgb = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
    else:
        processed_rgb = processed_img
        
    # Score-CAM Üret
    scorecam_img = generate_scorecam_standalone(model, processed_rgb, max_channels=32)
    
    # Kaydet
    output_dir = os.path.join(base_dir, 'poster_grafikleri')
    os.makedirs(output_dir, exist_ok=True)
    
    h, w = processed_rgb.shape[:2]
    scorecam_img = cv2.resize(scorecam_img, (w, h))
    yan_yana = cv2.hconcat([processed_rgb, scorecam_img])
    
    output_path = os.path.join(output_dir, 'test_scorecam_bagimsiz.jpg')
    cv2.imwrite(output_path, yan_yana)
    
    print(f"✅ İŞLEM TAMAM! Sonuç şuraya kaydedildi: \n{output_path}")
    print("Lütfen resmi açıp modelin odak noktasının (dişlere/dolgulara) düzelip düzelmediğini kontrol edin.")
    print("=" * 60)

if __name__ == "__main__":
    main()