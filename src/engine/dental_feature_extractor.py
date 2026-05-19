import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.applications.resnet50 import preprocess_input

class DentalFeatureExtractor:
    def __init__(self, model_type='resnet50', use_gpu=False):
        if not use_gpu:
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
            
        # Yeni mimarimize göre models klasörünün tam yolu
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.model_path = os.path.join(base_dir, 'models', 'dental_resnet50_base.h5')
        
        self.model = self._load_or_build_model()

    def _load_or_build_model(self):
        # Models klasörünü otomatik oluştur
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        # 1. Sabitlenmiş Model Varsa Doğrudan Yükle (API için)
        if os.path.exists(self.model_path):
            print(f"💾 Kayıtlı, sabit ağırlıklı YZ modeli yükleniyor: {os.path.basename(self.model_path)}")
            return load_model(self.model_path)
            
        # 2. Model Yoksa İnşa Et ve KAYDET (Veri Yükleyici için)
        print("🏗️ Yeni YZ modeli inşa ediliyor ve ağırlıkları sabitlenip kaydediliyor...")
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(400, 800, 3))
        
        # Özellik Sıkıştırma Katmanı
        x = GlobalAveragePooling2D()(base_model.output)
        x = Dense(512, activation='linear', name='feature_vector')(x)
        
        model = Model(inputs=base_model.input, outputs=x)
        
        # Amneziyi Önleyen Kayıt İşlemi
        model.save(self.model_path)
        print("✅ Model başarıyla 'models' klasörüne kaydedildi! Artık hep bu beyin kullanılacak.")
        return model

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Görüntüden 512 boyutlu sabit biyometrik özellikleri çıkarır."""
        
        # BOYUT HATASINI ÇÖZEN KISIM (SHAPE FIX)
        # 1. Görüntü Gri Tonlamalıysa (CLAHE Sonucu 2D olur), RGB'ye (3D) çevir
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        # 2. Görüntü saydam PNG ise (4 Kanal), 3 Kanala (RGB) düşür
        elif len(image.shape) == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            
        # 3. Modele girmesi için Batch boyutu ekle: (400, 800, 3) -> (1, 400, 800, 3)
        img_batch = np.expand_dims(image, axis=0)
            
        # ResNet standartlarına göre renkleri/pikselleri normalize et
        img_batch = preprocess_input(img_batch.astype(np.float32))
        
        # Sabit modelden tahmini al
        features = self.model.predict(img_batch, verbose=0)
        return features[0]

    def generate_gradcam(self, image: np.ndarray) -> np.ndarray:
        """
        Yapay zekanın kararı verirken röntgendeki hangi piksellere 
        odaklandığını (Isı Haritası - Grad-CAM) üretir.
        """
        # 1. Görüntü Kanal Ayarı
        if len(image.shape) == 2:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            img_rgb = image.copy()
            
        img_batch = np.expand_dims(img_rgb, axis=0)
        img_preprocessed = preprocess_input(img_batch.astype(np.float32))
        
        # 2. Grad-CAM için Özel Model Türetimi
        grad_model = Model(
            inputs=[self.model.inputs],
            outputs=[self.model.get_layer('conv5_block3_out').output, self.model.output]
        )
        
        # 3. Gradyan (Türev) Hesaplama
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_preprocessed)
            loss = tf.reduce_mean(predictions)
            
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # 4. Filtreleri Önem Derecesine Göre Çarp
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Negatif değerleri at ve normalize et
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
        # 5. Haritayı Gerçek Röntgene Giydir (Superimpose)
        heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
        heatmap_rgb = np.uint8(255 * heatmap_resized)
        
        heatmap_colored = cv2.applyColorMap(heatmap_rgb, cv2.COLORMAP_JET)
        superimposed_img = cv2.addWeighted(img_rgb, 0.6, heatmap_colored, 0.4, 0)
        
        return superimposed_img