import os
import sqlite3
import json
import hashlib
import numpy as np
import faiss
from datetime import datetime

class DentalDatabase:
    """
    Hibrit Veritabanı Mimarisi:
    - FAISS: Vektörleri milisaniyeler içinde aramak için (RAM bazlı Index)
    - SQLite: Metadata, dosya isimleri ve Audit Logları tutmak için (Disk bazlı DB)
    """
    def __init__(self, db_name: str = "dental_metadata.db", faiss_name: str = "dental_vectors.faiss"):
        # Dosyaların src/database/ klasöründe düzgün oluşmasını sağlıyoruz
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.db_path = os.path.join(base_dir, db_name)
        self.faiss_path = os.path.join(base_dir, faiss_name)
        
        self.feature_dim = 512 # ResNet50 sıkıştırılmış çıkış boyutu
        self.id_map = {} # SQL ID <-> Person Hash eşleşmesini bellekte tutar
        
        self._init_sqlite()
        self._init_faiss()

    def _init_sqlite(self):
        # check_same_thread=False ile FastAPI'nin çoklu thread (async) isteklerini çözüyoruz
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_hash TEXT NOT NULL,
                image_path TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()

    def _init_faiss(self):
        """Vektör arama motorunu diskten okur veya baştan oluşturur"""
        # Cosine Similarity aramak için L2 normalize + InnerProduct mimarisi
        self.base_index = faiss.IndexFlatIP(self.feature_dim) 
        self.index = faiss.IndexIDMap(self.base_index) # Kendi özel ID'lerimizi verebilmek için
        
        if os.path.exists(self.faiss_path):
            self.index = faiss.read_index(self.faiss_path)
            # Haritayı yeniden yükle
            self.cursor.execute("SELECT id, person_hash FROM records")
            for row in self.cursor.fetchall():
                self.id_map[row[0]] = row[1]
        else:
            print("🗂️ FAISS Index bulunamadı, yeni bir vektör tabanı oluşturuluyor...")

    def _hash_id(self, person_id: str) -> str:
        """KVKK/GDPR Uyumlu Kimlik Anonimleştirme"""
        return hashlib.sha256(str(person_id).encode()).hexdigest()

    def add_record(self, person_id: str, feature_vector: np.ndarray, image_path: str, metadata: dict = None) -> int:
        """Sisteme yeni bir radyografi kaydeder"""
        person_hash = self._hash_id(person_id)
        meta_str = json.dumps(metadata) if metadata else "{}"
        
        # 1. Metadata'yı SQLite'a yaz ve Record ID al
        self.cursor.execute(
            "INSERT INTO records (person_hash, image_path, metadata) VALUES (?, ?, ?)",
            (person_hash, image_path, meta_str)
        )
        self.conn.commit()
        record_id = self.cursor.lastrowid
        
        # 2. Vektörü FAISS (Yapay Zeka Belleğine) Yaz
        vector = np.array(feature_vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(vector) # Sisteme girerken normalize ediyoruz
        
        id_array = np.array([record_id], dtype=np.int64)
        self.index.add_with_ids(vector, id_array)
        
        self.id_map[record_id] = person_hash
        
        # Değişiklikleri diske kaydet
        faiss.write_index(self.index, self.faiss_path)
        return record_id

    def search(self, query_vector: np.ndarray, top_k: int = 5):
        """Verilen sorgu vektörüne en çok benzeyen (Top-K) adli kayıtları bulur"""
        if self.index.ntotal == 0:
            return np.array([[]]), np.array([[]]), {}
            
        # Sorguyu normalize et
        vector = np.array(query_vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(vector)
        
        # FAISS motorunda milisaniyelik tarama işlemi
        distances, indices = self.index.search(vector, top_k)
        
        return distances, indices, self.id_map

    def get_database_statistics(self) -> dict:
        self.cursor.execute("SELECT COUNT(DISTINCT person_hash) FROM records")
        unique_persons = self.cursor.fetchone()[0]
        return {
            'toplam_radyografi': self.index.ntotal,
            'tekil_kisi_sayisi': unique_persons,
            'faiss_index_durumu': "AKTİF" if self.index.ntotal > 0 else "BOŞ"
        }

    def close(self):
        if self.conn:
            self.conn.close()