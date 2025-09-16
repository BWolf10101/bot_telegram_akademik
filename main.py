# Bot Telegram Informasi Kampus dengan SVM (Improved Version)
import logging
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
import pickle
import re
import os
import hashlib
import time
from datetime import datetime, timedelta
from collections import defaultdict
import difflib

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Setup logging with more detailed configuration
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO,
    handlers=[
        logging.FileHandler('campus_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SecurityManager:
    """Mengelola keamanan bot"""
    
    def __init__(self):
        self.rate_limits = defaultdict(list)
        self.blocked_users = set()
        self.max_messages_per_minute = 10
        self.max_messages_per_hour = 100
        self.suspicious_patterns = [
            r'<script.*?>.*?</script>',  # XSS patterns
            r'sql.*?(drop|delete|insert|update)',  # SQL injection patterns
            r'[;\'\"\\]',  # Potential injection characters
            r'\.\./',  # Path traversal
        ]
    
    def is_rate_limited(self, user_id):
        """Check if user is rate limited"""
        now = datetime.now()
        user_messages = self.rate_limits[user_id]
        
        # Remove old messages (older than 1 hour)
        user_messages[:] = [msg_time for msg_time in user_messages 
                           if now - msg_time < timedelta(hours=1)]
        
        # Check per-minute limit
        recent_messages = [msg_time for msg_time in user_messages 
                          if now - msg_time < timedelta(minutes=1)]
        
        if len(recent_messages) >= self.max_messages_per_minute:
            return True, "Terlalu banyak pesan dalam 1 menit"
        
        # Check per-hour limit
        if len(user_messages) >= self.max_messages_per_hour:
            return True, "Terlalu banyak pesan dalam 1 jam"
        
        # Add current message
        user_messages.append(now)
        return False, None
    
    def is_blocked(self, user_id):
        """Check if user is blocked"""
        return user_id in self.blocked_users
    
    def block_user(self, user_id):
        """Block a user"""
        self.blocked_users.add(user_id)
        logger.warning(f"User {user_id} has been blocked")
    
    def sanitize_input(self, text):
        """Sanitize user input"""
        if not text:
            return ""
        
        # Check for suspicious patterns
        for pattern in self.suspicious_patterns:
            if re.search(pattern, text.lower()):
                logger.warning(f"Suspicious pattern detected: {pattern}")
                return ""
        
        # Basic sanitization
        text = re.sub(r'[<>]', '', text)  # Remove HTML tags
        text = text.strip()
        
        # Limit length
        if len(text) > 500:
            text = text[:500]
        
        return text

class ImprovedCampusInfoBot:
    def __init__(self):
        # Enhanced vectorizer with more features
        self.vectorizer = TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            stop_words=None  # We'll handle stopwords separately
        )
        
        # Enhanced SVM with better parameters
        self.svm_model = SVC(
            kernel='rbf',
            probability=True,
            random_state=42,
            C=1.0,
            gamma='scale'
        )
        
        self.label_encoder = LabelEncoder()
        self.stemmer = StemmerFactory().create_stemmer()
        self.stopword_remover = StopWordRemoverFactory().create_stop_word_remover()
        self.security_manager = SecurityManager()
        
        self.is_trained = False
        self.semester_data = {}
        self.model_version = "1.0"
        self.training_history = []
        
        # Enhanced preprocessing with custom stopwords
        self.custom_stopwords = {
            'ya', 'iya', 'ok', 'oke', 'hai', 'halo', 'selamat', 'pagi', 'siang', 'malam',
            'terima', 'kasih', 'thanks', 'tolong', 'mohon', 'please', 'bisa', 'boleh'
        }
        
    def enhanced_preprocess_text(self, text):
        """Enhanced preprocessing with better text cleaning"""
        if not text:
            return ""
        
        # Normalize text
        text = text.lower().strip()
        
        # Handle common abbreviations
        abbreviations = {
            'dosen': 'dosen',
            'matkul': 'mata kuliah',
            'sks': 'sistem kredit semester',
            'ipk': 'indeks prestasi kumulatif',
            'krs': 'kartu rencana studi',
            'uas': 'ujian akhir semester',
            'uts': 'ujian tengah semester',
            'nim': 'nomor induk mahasiswa',
            'nip': 'nomor induk pegawai'
        }
        
        for abbr, full in abbreviations.items():
            text = text.replace(abbr, full)
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove stopwords
        text = self.stopword_remover.remove(text)
        
        # Remove custom stopwords
        words = text.split()
        words = [word for word in words if word not in self.custom_stopwords]
        text = ' '.join(words)
        
        # Stemming
        text = self.stemmer.stem(text)
        
        return text.strip()
    
    def calculate_text_similarity(self, text1, text2):
        """Calculate similarity between two texts"""
        return difflib.SequenceMatcher(None, text1, text2).ratio()
    
    def load_dataset(self, file_paths):
        """Enhanced dataset loading with validation"""
        try:
            dfs = []
            total_files = 0
            
            for category, paths in file_paths.items():
                if isinstance(paths, str):
                    paths = [paths]
                
                for path in paths:
                    if os.path.exists(path):
                        try:
                            df = pd.read_csv(path, encoding='utf-8')
                            
                            # Validate required columns
                            required_columns = ['pertanyaan', 'jawaban']
                            if not all(col in df.columns for col in required_columns):
                                logger.warning(f"File {path} missing required columns")
                                continue
                            
                            # Data cleaning
                            df = df.dropna(subset=['pertanyaan', 'jawaban'])
                            df['pertanyaan'] = df['pertanyaan'].astype(str)
                            df['jawaban'] = df['jawaban'].astype(str)
                            
                            # Remove duplicates
                            df = df.drop_duplicates(subset=['pertanyaan'])
                            
                            # Filter out very short questions/answers
                            df = df[df['pertanyaan'].str.len() > 5]
                            df = df[df['jawaban'].str.len() > 10]
                            
                            df['kategori'] = category
                            dfs.append(df)
                            total_files += 1
                            
                            logger.info(f"✅ {path}: {len(df)} valid records loaded")
                            
                        except Exception as e:
                            logger.error(f"❌ Error loading {path}: {e}")
                    else:
                        logger.warning(f"📁 File not found: {path}")
            
            if not dfs:
                raise ValueError("No valid datasets found")
            
            # Combine all datasets
            combined_df = pd.concat(dfs, ignore_index=True)
            
            # Final validation
            if len(combined_df) < 10:
                logger.warning("Dataset is very small, model accuracy may be low")
            
            logger.info(f"🎯 Dataset loaded: {len(combined_df)} records from {total_files} files")
            logger.info(f"📊 Categories: {combined_df['kategori'].value_counts().to_dict()}")
            
            return combined_df
            
        except Exception as e:
            logger.error(f"❌ Critical error loading dataset: {e}")
            return None
    
    def load_semester_data(self):
        """Enhanced semester data loading"""
        self.semester_data = {}
        loaded_semesters = 0
        
        for i in range(1, 9):
            file_path = f'data/smset/semester{i}.csv'
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path, encoding='utf-8')
                    
                    # Validate semester data structure
                    required_cols = ['mata_kuliah', 'hari', 'waktu', 'dosen']
                    if all(col in df.columns for col in required_cols):
                        df = df.dropna(subset=required_cols)
                        self.semester_data[f'semester{i}'] = df
                        loaded_semesters += 1
                        logger.info(f"✅ Semester {i} data loaded: {len(df)} courses")
                    else:
                        logger.warning(f"⚠️ Semester {i} missing required columns")
                        
                except Exception as e:
                    logger.error(f"❌ Error loading semester {i}: {e}")
        
        logger.info(f"📅 Total semester data loaded: {loaded_semesters}/8")
    
    def train_model(self, dataset_paths):
        """Enhanced model training with hyperparameter tuning"""
        start_time = time.time()
        
        # Load dataset
        df = self.load_dataset(dataset_paths)
        if df is None:
            return False
        
        # Load semester data
        self.load_semester_data()
        
        # Enhanced preprocessing
        logger.info("🔄 Preprocessing data...")
        df['pertanyaan_clean'] = df['pertanyaan'].apply(self.enhanced_preprocess_text)
        
        # Remove empty questions after preprocessing
        df = df[df['pertanyaan_clean'].str.strip() != '']
        
        if len(df) < 5:
            logger.error("❌ Insufficient data after preprocessing")
            return False
        
        # Prepare features and labels
        X_text = df['pertanyaan_clean'].tolist()
        y = df['kategori'].tolist()
        
        # Check class distribution
        class_counts = pd.Series(y).value_counts()
        logger.info(f"📊 Class distribution: {class_counts.to_dict()}")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Feature extraction
        logger.info("🔍 Extracting features...")
        X = self.vectorizer.fit_transform(X_text)
        
        # Train-test split with stratification
        test_size = min(0.3, 0.5) if len(df) < 20 else 0.2
        
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42, 
                stratify=y_encoded
            )
        except ValueError:
            # If stratification fails, use random split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42
            )
        
        # Hyperparameter tuning (if dataset is large enough)
        if len(df) > 50:
            logger.info("🎯 Tuning hyperparameters...")
            param_grid = {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.01, 0.1],
                'kernel': ['rbf', 'linear']
            }
            
            grid_search = GridSearchCV(
                SVC(probability=True, random_state=42),
                param_grid,
                cv=min(5, len(df) // 10),
                scoring='accuracy',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            self.svm_model = grid_search.best_estimator_
            
            logger.info(f"🏆 Best parameters: {grid_search.best_params_}")
            logger.info(f"🎯 Best CV score: {grid_search.best_score_:.3f}")
        else:
            # Use default parameters for small datasets
            self.svm_model.fit(X_train, y_train)
        
        # Model evaluation
        y_pred = self.svm_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Detailed evaluation
        logger.info(f"📈 Model Performance:")
        logger.info(f"   Accuracy: {accuracy:.3f}")
        logger.info(f"   Training time: {time.time() - start_time:.2f} seconds")
        
        # Classification report
        report = classification_report(y_test, y_pred, 
                                     target_names=self.label_encoder.classes_)
        logger.info(f"📊 Classification Report:\n{report}")
        
        # Save training information
        self.df = df
        self.is_trained = True
        self.model_version = f"v{len(self.training_history) + 1}.0"
        
        training_info = {
            'timestamp': datetime.now().isoformat(),
            'accuracy': accuracy,
            'data_size': len(df),
            'version': self.model_version
        }
        self.training_history.append(training_info)
        
        # Save model
        self.save_model()
        
        logger.info("✅ Model training completed successfully!")
        return True
    
    def save_model(self):
        """Enhanced model saving with metadata"""
        try:
            model_data = {
                'vectorizer': self.vectorizer,
                'svm_model': self.svm_model,
                'label_encoder': self.label_encoder,
                'df': self.df,
                'model_version': self.model_version,
                'training_history': self.training_history,
                'created_at': datetime.now().isoformat()
            }
            
            # Create backup of existing model
            if os.path.exists('campus_bot_model.pkl'):
                backup_name = f'campus_bot_model_backup_{int(time.time())}.pkl'
                os.rename('campus_bot_model.pkl', backup_name)
                logger.info(f"💾 Backup created: {backup_name}")
            
            with open('campus_bot_model.pkl', 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info("💾 Model saved successfully!")
            
        except Exception as e:
            logger.error(f"❌ Error saving model: {e}")
    
    def load_model(self):
        """Enhanced model loading with validation"""
        try:
            with open('campus_bot_model.pkl', 'rb') as f:
                model_data = pickle.load(f)
            
            # Validate model data
            required_keys = ['vectorizer', 'svm_model', 'label_encoder', 'df']
            if not all(key in model_data for key in required_keys):
                raise ValueError("Invalid model file format")
            
            self.vectorizer = model_data['vectorizer']
            self.svm_model = model_data['svm_model']
            self.label_encoder = model_data['label_encoder']
            self.df = model_data['df']
            self.model_version = model_data.get('model_version', 'v1.0')
            self.training_history = model_data.get('training_history', [])
            
            self.is_trained = True
            
            # Load semester data
            self.load_semester_data()
            
            logger.info(f"✅ Model loaded successfully! Version: {self.model_version}")
            return True
            
        except FileNotFoundError:
            logger.warning("📁 Model file not found. Please train the model first.")
            return False
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            return False
    
    def get_enhanced_response(self, question, user_id=None):
        """Enhanced response generation with better accuracy"""
        if not self.is_trained:
            return {
                'answer': "🤖 Bot belum siap. Silakan tunggu proses pelatihan selesai.",
                'category': 'system',
                'confidence': 0.0,
                'suggestions': []
            }
        
        # Security check
        if user_id:
            if self.security_manager.is_blocked(user_id):
                return {
                    'answer': "❌ Akses ditolak.",
                    'category': 'security',
                    'confidence': 0.0,
                    'suggestions': []
                }
            
            is_limited, limit_msg = self.security_manager.is_rate_limited(user_id)
            if is_limited:
                return {
                    'answer': f"⏰ {limit_msg}. Silakan tunggu sebentar.",
                    'category': 'security',
                    'confidence': 0.0,
                    'suggestions': []
                }
        
        # Sanitize input
        original_question = question
        question = self.security_manager.sanitize_input(question)
        
        if not question:
            return {
                'answer': "⚠️ Pertanyaan tidak valid atau mengandung konten yang tidak diizinkan.",
                'category': 'security',
                'confidence': 0.0,
                'suggestions': []
            }
        
        # Handle semester commands
        if question.lower().startswith('/semester') or question.lower().startswith('semester'):
            return self.handle_semester_query(question)
        
        # Preprocess question
        clean_question = self.enhanced_preprocess_text(question)
        
        if not clean_question.strip():
            return {
                'answer': "🤔 Maaf, saya tidak dapat memahami pertanyaan Anda. Silakan coba dengan kata-kata yang lebih jelas.",
                'category': 'unknown',
                'confidence': 0.0,
                'suggestions': self.get_suggestions()
            }
        
        # Get prediction
        question_vector = self.vectorizer.transform([clean_question])
        predicted_category = self.svm_model.predict(question_vector)[0]
        prediction_proba = self.svm_model.predict_proba(question_vector)[0]
        confidence = np.max(prediction_proba)
        
        # Get category name
        category_name = self.label_encoder.inverse_transform([predicted_category])[0]
        
        # Find best matching answer
        best_answer, similarity_score = self.find_best_answer(clean_question, category_name)
        
        # Adjust confidence based on similarity
        adjusted_confidence = confidence * similarity_score
        
        # Generate suggestions for low confidence answers
        suggestions = []
        if adjusted_confidence < 0.6:
            suggestions = self.get_suggestions(category_name)
        
        return {
            'answer': best_answer,
            'category': category_name,
            'confidence': adjusted_confidence,
            'suggestions': suggestions,
            'similarity_score': similarity_score
        }
    
    def find_best_answer(self, clean_question, category_name):
        """Find the best matching answer using similarity scoring"""
        category_data = self.df[self.df['kategori'] == category_name]
        
        if len(category_data) == 0:
            return "❓ Maaf, saya belum memiliki informasi untuk kategori ini.", 0.0
        
        best_answer = ""
        best_similarity = 0.0
        
        # Compare with all questions in the category
        for _, row in category_data.iterrows():
            row_question_clean = self.enhanced_preprocess_text(row['pertanyaan'])
            similarity = self.calculate_text_similarity(clean_question, row_question_clean)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_answer = row['jawaban']
        
        # If no good match found, use the first answer
        if best_similarity < 0.3:
            best_answer = category_data.iloc[0]['jawaban']
            best_similarity = 0.3
        
        # Enhance answer based on category
        if category_name == 'jadwal':
            best_answer += "\n\n📅 Untuk melihat jadwal lengkap per semester, gunakan:\n"
            for i in range(1, 9):
                if f'semester{i}' in self.semester_data:
                    best_answer += f"• /semester{i} - Semester {i}\n"
        
        return best_answer, best_similarity
    
    def handle_semester_query(self, question):
        """Handle semester-specific queries"""
        # Extract semester number
        semester_match = re.search(r'semester(\d+)', question.lower())
        if semester_match:
            semester_num = semester_match.group(1)
            semester_key = f'semester{semester_num}'
            
            if semester_key in self.semester_data:
                df = self.semester_data[semester_key]
                response = f"📅 *Jadwal Semester {semester_num}*\n\n"
                
                for _, row in df.iterrows():
                    response += f"🔸 *{row['mata_kuliah']}*\n"
                    response += f"   📍 {row['hari']} • {row['waktu']}\n"
                    response += f"   👨‍🏫 {row['dosen']}\n\n"
                
                return {
                    'answer': response,
                    'category': 'jadwal',
                    'confidence': 1.0,
                    'suggestions': []
                }
        
        return {
            'answer': "❓ Semester tidak ditemukan. Gunakan format: /semester1 hingga /semester8",
            'category': 'unknown',
            'confidence': 0.0,
            'suggestions': [f"/semester{i}" for i in range(1, 9)]
        }
    
    def get_suggestions(self, category=None):
        """Get helpful suggestions for users"""
        if category == 'akademik':
            return [
                "Bagaimana cara mendaftar mata kuliah?",
                "Apa itu sistem kredit semester?",
                "Kapan batas waktu mengisi KRS?"
            ]
        elif category == 'fasilitas':
            return [
                "Dimana lokasi perpustakaan?",
                "Jam buka laboratorium komputer?",
                "Fasilitas apa saja yang tersedia?"
            ]
        elif category == 'jadwal':
            return [
                "Kapan jadwal ujian semester?",
                "Bagaimana cara melihat jadwal dosen?",
                "/semester1 - Lihat jadwal semester 1"
            ]
        else:
            return [
                "Tanyakan tentang akademik, fasilitas, atau jadwal",
                "Gunakan kata kunci yang spesifik",
                "Ketik /help untuk bantuan"
            ]

# Initialize bot with security
campus_bot = ImprovedCampusInfoBot()

# Enhanced Telegram Bot Functions
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced start command"""
    user_id = update.effective_user.id
    username = update.effective_user.username or "Unknown"
    
    logger.info(f"👤 User {user_id} ({username}) started the bot")
    
    welcome_message = f"""
🎓 *Selamat Datang di Bot Informasi Kampus!*

Halo {update.effective_user.first_name}! 👋

Saya adalah asisten virtual yang di ciptakan oleh Raidit Akbar developer system ini, yang membantu Anda mendapatkan informasi kampus.

🔧 *Fitur Utama:*
• 🤖 AI dengan akurasi tinggi untuk menjawab pertanyaan
• 📅 Jadwal lengkap per semester
• 🔒 Sistem keamanan terintegrasi
• 💡 Saran otomatis untuk pertanyaan yang lebih baik

⚡ *Perintah Tersedia:*
• /start - Mulai bot
• /help - Panduan lengkap
• /status - Status model AI
• /semester1-8 - Jadwal per semester

💬 *Cara Penggunaan:*
Cukup ketik pertanyaan Anda tentang kampus, dan saya akan memberikan jawaban yang akurat!

🎯 *Contoh Pertanyaan:*
• "Bagaimana cara mendaftar mata kuliah?"
• "Dimana lokasi perpustakaan kampus?"
• "Kapan jadwal ujian semester?"

Mulai bertanya sekarang! 🚀
    """
    
    await update.message.reply_text(welcome_message, parse_mode='Markdown')

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced help command"""
    help_text = """
🤖 *Panduan Lengkap Bot Informasi Kampus*

🎯 *Cara Optimal Menggunakan Bot:*

*1. Bertanya dengan Jelas:*
• Gunakan kalimat lengkap dan jelas
• Sertakan konteks yang spesifik
• Hindari singkatan yang ambigu

*2. Kategori Informasi:*
🎓 *Akademik:* Perkuliahan, mata kuliah, sistem kredit
🏢 *Fasilitas:* Perpustakaan, laboratorium, aula
📅 *Jadwal:* Kuliah, ujian, dosen
💰 *Keuangan:* Pembayaran, biaya kuliah
📋 *Pendaftaran:* Prosedur masuk, syarat

*3. Perintah Jadwal:*
/semester1 - /semester8 untuk jadwal spesifik

*4. Tips Mendapatkan Jawaban Terbaik:*
• Gunakan kata kunci yang tepat
• Spesifikkan apa yang Anda butuhkan
• Jika jawaban kurang tepat, coba kata kunci lain

*5. Keamanan:*
• Maksimal 10 pesan per menit
• Maksimal 100 pesan per jam
• Input otomatis disaring untuk keamanan

❓ *Butuh Bantuan Lebih?*
Hubungi admin Akbar Project,atau coba contoh pertanyaan di /start

🔄 *Bot ini terus belajar untuk memberikan layanan yang lebih baik!*
    """
    
    await update.message.reply_text(help_text, parse_mode='Markdown')

async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced status command"""
    if campus_bot.is_trained:
        # Get model statistics
        total_data = len(campus_bot.df) if hasattr(campus_bot, 'df') else 0
        categories = len(campus_bot.label_encoder.classes_) if hasattr(campus_bot.label_encoder, 'classes_') else 0
        semester_count = len(campus_bot.semester_data)
        
        status_text = f"""
✅ *Status Bot: AKTIF*

📊 *Statistik Model:*
• Versi: {campus_bot.model_version}
• Total Data: {total_data:,} pertanyaan
• Kategori: {categories} kategori
• Data Semester: {semester_count}/8 semester

🎯 *Performa:*
• Status: Siap melayani
• Akurasi: Tinggi dengan sistem validasi
• Keamanan: Aktif

⏰ *Terakhir Diperbarui:*
{datetime.now().strftime('%d %B %Y, %H:%M WIB')}

🚀 *Siap menjawab pertanyaan Anda!*
        """
    else:
        status_text = """
❌ *Status Bot: TIDAK AKTIF*

⚠️ Model belum dilatih atau tidak dapat dimuat.
📞 Hubungi administrator untuk bantuan.

🔄 Admin dapat menggunakan /train untuk melatih model.
        """
    
    await update.message.reply_text(status_text, parse_mode='Markdown')

async def train_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced train command with better security"""
    # Enhanced admin verification
    ADMIN_IDS = [5713120332]  # Replace with actual admin IDs
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS:
        logger.warning(f"🚫 Unauthorized train attempt by user {user_id}")
        await update.message.reply_text("❌ Akses ditolak. Perintah ini hanya untuk administrator.")
        return
    
    logger.info(f"🔧 Training initiated by admin {user_id}")
    
    # Send initial message
    status_msg = await update.message.reply_text("🔄 *Memulai Pelatihan Model...*\n\n⏳ Mohon tunggu, proses ini membutuhkan waktu.", parse_mode='Markdown')
    
    # Dataset configuration
    dataset_paths = {
        'akademik': ['data/akademik/perkuliahan.csv'],
        'fasilitas': [
            'data/fasilitas/aula.csv',
            'data/fasilitas/ekskul.csv',
            'data/fasilitas/labor.csv',
            'data/fasilitas/perpustakaan.csv'
        ],
        'jadwal': [
            'data/jadwal/jadwal_dosen.csv',
            'data/jadwal/jadwal_mahasiswa.csv'
        ],
        'keuangan': ['data/keuangan/pembayaran.csv'],
        'pendaftaran': ['data/pendaftaran/pendaftaran_mhsw.csv']
    }
    
    try:
        # Update status
        await status_msg.edit_text("🔄 *Memuat Dataset...*\n\n📁 Membaca file data...", parse_mode='Markdown')
        
        # Train model
        success = campus_bot.train_model(dataset_paths)
        
        if success:
            # Get training statistics
            total_data = len(campus_bot.df) if hasattr(campus_bot, 'df') else 0
            categories = len(campus_bot.label_encoder.classes_) if hasattr(campus_bot.label_encoder, 'classes_') else 0
            
            success_message = f"""
✅ *Pelatihan Model Berhasil!*

📊 *Hasil Pelatihan:*
• Versi Model: {campus_bot.model_version}
• Total Data: {total_data:,} pertanyaan
• Kategori: {categories} kategori
• Semester Data: {len(campus_bot.semester_data)}/8 semester

🎯 *Status:* Model siap digunakan
⏰ *Waktu:* {datetime.now().strftime('%d %B %Y, %H:%M WIB')}

🚀 *Bot sekarang siap melayani dengan akurasi tinggi!*
            """
            
            await status_msg.edit_text(success_message, parse_mode='Markdown')
            logger.info("✅ Model training completed successfully")
            
        else:
            error_message = """
❌ *Pelatihan Model Gagal!*

⚠️ *Kemungkinan Penyebab:*
• Dataset tidak ditemukan atau kosong
• Format file tidak sesuai
• Data tidak mencukupi untuk pelatihan

🔧 *Solusi:*
• Periksa ketersediaan file dataset
• Pastikan format CSV sesuai
• Hubungi developer untuk bantuan

📋 *Periksa log untuk detail error*
            """
            
            await status_msg.edit_text(error_message, parse_mode='Markdown')
            logger.error("❌ Model training failed")
            
    except Exception as e:
        error_message = f"""
❌ *Error Saat Pelatihan!*

🐛 *Error:* {str(e)[:100]}...

📞 *Hubungi developer dengan informasi error ini*
        """
        
        await status_msg.edit_text(error_message, parse_mode='Markdown')
        logger.error(f"❌ Training error: {e}")

async def semester_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced semester command handler"""
    user_id = update.effective_user.id
    semester_query = update.message.text.lower()
    
    # Security check
    if campus_bot.security_manager.is_blocked(user_id):
        await update.message.reply_text("❌ Akses ditolak.")
        return
    
    # Get response
    response = campus_bot.get_enhanced_response(semester_query, user_id)
    
    # Format and send response
    await send_formatted_response(update, response)

async def handle_question(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced question handler"""
    user_id = update.effective_user.id
    username = update.effective_user.username or "Unknown"
    question = update.message.text
    
    # Log the question
    logger.info(f"❓ Question from {user_id} ({username}): {question[:50]}...")
    
    # Security check
    if campus_bot.security_manager.is_blocked(user_id):
        await update.message.reply_text("❌ Akses ditolak.")
        return
    
    # Get enhanced response
    response = campus_bot.get_enhanced_response(question, user_id)
    
    # Log the response
    logger.info(f"✅ Response to {user_id}: {response['category']} (confidence: {response['confidence']:.2f})")
    
    # Send formatted response
    await send_formatted_response(update, response)

async def send_formatted_response(update: Update, response):
    """Send formatted response to user"""
    try:
        answer = response['answer']
        category = response['category']
        confidence = response['confidence']
        suggestions = response.get('suggestions', [])
        
        # Choose emoji based on confidence
        if confidence > 0.8:
            confidence_emoji = "🟢"
            confidence_text = "Tinggi"
        elif confidence > 0.6:
            confidence_emoji = "🟡"
            confidence_text = "Sedang"
        elif confidence > 0.4:
            confidence_emoji = "🟠"
            confidence_text = "Rendah"
        else:
            confidence_emoji = "🔴"
            confidence_text = "Sangat Rendah"
        
        # Format main response
        if category in ['security', 'system']:
            response_text = answer
        else:
            response_text = f"{answer}\n\n"
            
            # Add confidence info for non-perfect answers
            if confidence < 1.0:
                response_text += f"{confidence_emoji} *Tingkat Kepercayaan:* {confidence_text} ({confidence:.2f})\n"
                response_text += f"🏷️ *Kategori:* {category.title()}\n"
        
        # Add suggestions for low confidence answers
        if suggestions and confidence < 0.6:
            response_text += f"\n💡 *Saran Pertanyaan:*\n"
            for i, suggestion in enumerate(suggestions[:3], 1):
                response_text += f"{i}. {suggestion}\n"
        
        # Add help hint for very low confidence
        if confidence < 0.4:
            response_text += f"\n❓ *Tidak menemukan jawaban yang tepat?*\n"
            response_text += f"• Coba gunakan kata kunci yang berbeda\n"
            response_text += f"• Ketik /help untuk panduan\n"
            response_text += f"• Hubungi admin jika masalah berlanjut"
        
        await update.message.reply_text(response_text, parse_mode='Markdown')
        
    except Exception as e:
        logger.error(f"❌ Error sending response: {e}")
        await update.message.reply_text(
            "⚠️ Terjadi kesalahan saat mengirim jawaban. Silakan coba lagi.",
            parse_mode='Markdown'
        )

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Enhanced error handler"""
    error_msg = str(context.error)
    user_id = update.effective_user.id if update and update.effective_user else "Unknown"
    
    logger.error(f"❌ Error for user {user_id}: {error_msg}")
    
    # Send user-friendly error message
    if update and update.message:
        await update.message.reply_text(
            "⚠️ Terjadi kesalahan sistem. Tim teknis telah diberitahu.\n\n"
            "🔄 Silakan coba lagi dalam beberapa saat atau hubungi admin.",
            parse_mode='Markdown'
        )

def main():
    """Enhanced main function"""
    # Configuration
    BOT_TOKEN = "7933510381:AAGEj0Cobq3ozErLABoZvkhi9KvGmeCra3k"
    
    # Security warning about token
    logger.warning("⚠️ SECURITY: Bot token should be stored in environment variables!")
    
    try:
        # Initialize bot
        logger.info("🤖 Initializing Campus Info Bot...")
        
        # Try to load existing model
        model_loaded = campus_bot.load_model()
        if model_loaded:
            logger.info("✅ Model loaded successfully")
        else:
            logger.warning("⚠️ No existing model found - admin needs to train first")
        
        # Create application
        application = Application.builder().token(BOT_TOKEN).build()
        
        # Add command handlers
        application.add_handler(CommandHandler("start", start))
        application.add_handler(CommandHandler("help", help_command))
        application.add_handler(CommandHandler("status", status_command))
        application.add_handler(CommandHandler("train", train_command))
        
        # Add semester command handlers
        for i in range(1, 9):
            application.add_handler(CommandHandler(f"semester{i}", semester_command))
        
        # Add message handler
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_question))
        
        # Add error handler
        application.add_error_handler(error_handler)
        
        # Start bot
        logger.info("🚀 Starting Campus Info Bot...")
        logger.info("✅ Bot is ready to serve!")
        
        # Run bot
        application.run_polling(
            allowed_updates=Update.ALL_TYPES,
            drop_pending_updates=True
        )
        
    except Exception as e:
        logger.error(f"❌ Critical error starting bot: {e}")
        print(f"\n🚨 CRITICAL ERROR: {e}")
        print("\n🔧 TROUBLESHOOTING STEPS:")
        print("1. Check internet connection")
        print("2. Verify bot token is correct")
        print("3. Ensure all dependencies are installed:")
        print("   pip install python-telegram-bot scikit-learn pandas numpy")
        print("   pip install Sastrawi")
        print("4. Check Python version (3.8+ recommended)")
        print("5. Verify file permissions for model saving")
        print("\n📞 If issues persist, contact the developer")

if __name__ == '__main__':
    main()