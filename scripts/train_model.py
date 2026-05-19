import os
import sys
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# src klasörünü sisteme tanıtıyoruz
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src'))

from engine.dental_preprocessing import DentalImagePreprocessor

def load_training_data():
    print("📂 Çoğaltılmış eğitim verileri RAM'e yükleniyor (Bu biraz sürebilir)...")
    csv_path = os.path.join(base_dir, 'data', 'cogaltilmis_eslestirme.csv')
    img_dir = os.path.join(base_dir, 'data', 'images_augmented')
    
    # Haritayı oku
    df = pd.read_csv(csv_path, header=None, names=["Kimlik", "Dosya"])
    preprocessor = DentalImagePreprocessor()
    
    X, y = [], []
    basarili = 0
    
    for _, row in df.iterrows():
        kimlik = str(row['Kimlik'])
        # Dosya uzantısı yoksa ekle
        dosya = str(row['Dosya']) 
        if not dosya.lower().endswith(('.png', '.jpg', '.jpeg')):
            dosya += ".jpg"
            
        img_path = os.path.join(img_dir, dosya)
        
        if not os.path.exists(img_path):
            continue
            
        try:
            # 1. Ön İşleme (CLAHE vb. uygula)
            processed_img = preprocessor.preprocess(img_path)
            
            # 2. Kanal Ayarı (Model RGB Bekler)
            if len(processed_img.shape) == 2:
                processed_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
            elif len(processed_img.shape) == 3 and processed_img.shape[2] == 4:
                processed_img = cv2.cvtColor(processed_img, cv2.COLOR_BGRA2BGR)
                
            # 3. Modele girmeye hazır (Batch) formata getir
            processed_img = preprocess_input(processed_img.astype(np.float32))
            
            X.append(processed_img)
            y.append(kimlik)
            basarili += 1
            
            if basarili % 100 == 0:
                print(f"   ► {basarili} resim başarıyla işlendi...")
        except Exception as e:
            print(f"   ⚠️ Atlandı ({dosya}): İşleme hatası -> {e}")
            
    return np.array(X), np.array(y)

def train_dental_net():
    print("=" * 60)
    print("🚀 DENTAL-NET YAPAY ZEKA EĞİTİMİ BAŞLIYOR (FINE-TUNING)")
    print("=" * 60)
    
    # 1. Verileri Yükle ve Etiketleri Hazırla
    X, y = load_training_data()
    if len(X) == 0:
        print("❌ Eğitim için geçerli veri bulunamadı!")
        return
        
    print(f"✅ Toplam {len(X)} adet röntgen başarıyla yüklendi.")
    
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    num_classes = len(encoder.classes_)
    y_categorical = to_categorical(y_encoded)
    
    # Eğitim (%80) ve Validasyon (%20) olarak ayır
    X_train, X_val, y_train, y_val = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
    
    # 2. Mevcut Temel Modeli (Sabitlenmiş Beyni) Yükle
    model_path = os.path.join(base_dir, 'models', 'dental_resnet50_base.h5')
    finetuned_path = os.path.join(base_dir, 'models', 'dental_resnet50_finetuned.h5')
    
    if not os.path.exists(model_path):
        print(f"❌ Temel model bulunamadı: {model_path}")
        print("Lütfen önce sistemi bir kez çalıştırarak base modelin oluşmasını sağlayın.")
        return
        
    print(f"🧠 Temel model yükleniyor: {os.path.basename(model_path)}")
    base_model = load_model(model_path)
    
    # 3. Eğitilebilir Sınıflandırıcı Kafa (Head) Ekle
    # 512'lik vektörü alıp, toplam hasta sayısına (num_classes) bölüyoruz
    x = Dropout(0.5)(base_model.output) # Aşırı ezberlemeyi (Overfitting) engeller
    preds = Dense(num_classes, activation='softmax', name='temporary_classifier')(x)
    
    training_model = Model(inputs=base_model.input, outputs=preds)
    
    # 4. Katmanları Dondur / Çöz
    # ResNet'in ilk katmanlarını (kenar, çizgi bulan kısımları) dondur,
    # Sadece en sonundaki "diş anatomisini" anlayacak katmanları eğitime aç.
    for layer in training_model.layers[:-30]: 
        layer.trainable = False
        
    print("⚙️ Model derleniyor (Adam Optimizer)...")
    training_model.compile(optimizer=Adam(learning_rate=0.0001), 
                           loss='categorical_crossentropy', 
                           metrics=['accuracy'])
    
    # 5. Eğitimi Başlat
    print("⏳ Eğitim başlıyor (10 Epoch)...")
    training_model.fit(X_train, y_train, 
                       validation_data=(X_val, y_val),
                       epochs=10, 
                       batch_size=8) # Bilgisayarı yormamak için batch_size'ı 8'de tutuyoruz
                       
    # 6. Sınıflandırıcı Kafayı Kes ve Sadece Vektör Çıkarıcıyı Kaydet
    print("\n🔪 Geçici kimlik sınıflandırma katmanı kesiliyor...")
    # 'feature_vector' isimli 512 boyutlu katmanı tekrar çıkış yapıyoruz
    final_model = Model(inputs=training_model.input, outputs=training_model.get_layer('feature_vector').output)
    
    final_model.save(finetuned_path)
    print(f"✅ MUHTEŞEM! Eğitilmiş yeni model (Dental-Net) kaydedildi: \n{finetuned_path}")
    print("=" * 60)

if __name__ == "__main__":
    train_dental_net()