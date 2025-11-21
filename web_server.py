from flask import Flask, request, jsonify, render_template_string
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from datetime import datetime
import base64
import io

app = Flask(__name__)

# Global model variables
model = None
tokenizer = None

def init_model():
    """Initialize model, called only once at startup"""
    global model, tokenizer
    model_path = "/mnt/e/Sa2VA-main/pretrained/Sa2VA-1B"
    try:
        print(f"Loading model: {model_path}")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
        ).eval()

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        print(f"Model loaded successfully: {model_path}")
        return True
        
    except Exception as e:
        print(f"Model loading failed: {e}")
        return False

def process_image_and_text(image_data, text_command):
    """Process image and text inference"""
    try:
        # Reset file stream and open image
        image_data.seek(0)
        img = Image.open(image_data).convert('RGB')

        print(f"Processing image size: {img.size}, command: {text_command}")

        # Preprocess text
        if "<image>" not in text_command:
            text_command = "<image>" + text_command
            
        # Build input dictionary
        input_dict = {
            'image': img,
            'text': text_command,
            'past_text': '',
            'mask_prompts': None,
            'tokenizer': tokenizer,
        }
        
        # Call model
        result = model.predict_forward(**input_dict)
        
        # Process result
        if hasattr(result, 'keys') and 'prediction' in result:
            prediction = result['prediction'].strip()
            # Clean output text
            prediction = prediction.replace("\n", " ").replace("  ", " ").replace("<s>", "")\
                .replace("<|im_end|>", '').replace("<|end|>", "").strip()
            return {
                "status": "success",
                "prediction": prediction,
                "timestamp": datetime.now().isoformat()
            }
        else:
            return {"error": "Model returned unexpected format"}
            
    except Exception as e:
        print(f"Inference error: {str(e)}")
        return {"error": f"Processing failed: {str(e)}"}

# HTML Interface Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VisionMate - Visual Assistance System Demo</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        .content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            padding: 30px;
        }
        @media (max-width: 768px) {
            .content {
                grid-template-columns: 1fr;
            }
        }
        .input-section, .output-section {
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border: 2px solid #e9ecef;
        }
        .section-title {
            color: #2c3e50;
            margin-bottom: 20px;
            font-size: 1.5em;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }
        .upload-area {
            border: 3px dashed #3498db;
            border-radius: 10px;
            padding: 40px 20px;
            text-align: center;
            margin-bottom: 20px;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #ecf0f1;
        }
        .upload-area:hover {
            background: #d6eaf8;
            border-color: #2980b9;
        }
        .upload-area i {
            font-size: 3em;
            color: #3498db;
            margin-bottom: 15px;
        }
        #imagePreview {
            max-width: 100%;
            max-height: 300px;
            border-radius: 10px;
            margin-top: 15px;
            display: none;
        }
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: bold;
            color: #2c3e50;
        }
        input, textarea, select {
            width: 100%;
            padding: 12px;
            border: 2px solid #bdc3c7;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s ease;
        }
        input:focus, textarea:focus, select:focus {
            outline: none;
            border-color: #3498db;
        }
        textarea {
            height: 100px;
            resize: vertical;
        }
        .btn {
            background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            transition: all 0.3s ease;
            width: 100%;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(52, 152, 219, 0.4);
        }
        .btn:disabled {
            background: #bdc3c7;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        .output-content {
            background: white;
            padding: 20px;
            border-radius: 8px;
            border: 2px solid #e9ecef;
            min-height: 200px;
            margin-bottom: 20px;
        }
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #3498db;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 2s linear infinite;
            margin: 0 auto 15px;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .result-item {
            background: #e8f4fc;
            margin: 10px 0;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #3498db;
        }
        .result-text {
            font-size: 16px;
            line-height: 1.6;
            color: #2c3e50;
        }
        .timestamp {
            font-size: 12px;
            color: #7f8c8d;
            margin-top: 8px;
        }
        .error {
            background: #fde8e8;
            border-left-color: #e74c3c;
            color: #c0392b;
        }
        .preset-commands {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-bottom: 20px;
        }
        .preset-btn {
            background: #ecf0f1;
            border: 2px solid #bdc3c7;
            padding: 10px;
            border-radius: 6px;
            cursor: pointer;
            text-align: center;
            transition: all 0.3s ease;
        }
        .preset-btn:hover {
            background: #3498db;
            color: white;
            border-color: #3498db;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>👁️ VisionMate</h1>
            <p>Visual Model-Assisted Blind System - Demo Interface</p>
        </div>
        
        <div class="content">
            <!-- Input Section -->
            <div class="input-section">
                <h2 class="section-title">📥 System Input</h2>
                
                <div class="upload-area" id="uploadArea">
                    <i>📷</i>
                    <h3>Click or Drag to Upload Image</h3>
                    <p>Supports JPG, PNG formats</p>
                    <input type="file" id="imageInput" accept="image/*" style="display: none;">
                    <img id="imagePreview" alt="Image Preview">
                </div>
                
                <div class="form-group">
                    <label for="textCommand">💬 Input Command:</label>
                    <textarea id="textCommand" placeholder="For example: Describe this image, What objects are in this picture, Read the text, etc...">Describe this image</textarea>
                </div>
                
                <div class="preset-commands">
                    <div class="preset-btn" data-command="Describe this image">Describe Image</div>
                    <div class="preset-btn" data-command="What objects are in this picture?">Detect Objects</div>
                    <div class="preset-btn" data-command="Read the text in this image">Read Text</div>
                    <div class="preset-btn" data-command="Are there any obstacles in front?">Obstacle Detection</div>
                </div>
                
                <button class="btn" id="processBtn" disabled>
                    🚀 Process Image
                </button>
            </div>
            
            <!-- Output Section -->
            <div class="output-section">
                <h2 class="section-title">📤 System Output</h2>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>AI is analyzing the image, please wait...</p>
                </div>
                
                <div class="output-content" id="outputContent">
                    <div style="text-align: center; color: #7f8c8d; padding: 40px;">
                        <p>👆 Please upload an image and enter a command</p>
                        <p>Analysis results will be displayed here</p>
                    </div>
                </div>
                
                <div class="audio-controls" style="margin-top: 20px;">
                    <label for="voiceSelect">🔊 Text-to-Speech:</label>
                    <select id="voiceSelect">
                        <option value="">Select Voice</option>
                    </select>
                    <button class="btn" id="speakBtn" style="margin-top: 10px;" disabled>
                        🔊 Speak Result
                    </button>
                </div>
            </div>
        </div>
    </div>

    <script>
        // DOM Elements
        const imageInput = document.getElementById('imageInput');
        const uploadArea = document.getElementById('uploadArea');
        const imagePreview = document.getElementById('imagePreview');
        const textCommand = document.getElementById('textCommand');
        const processBtn = document.getElementById('processBtn');
        const loading = document.getElementById('loading');
        const outputContent = document.getElementById('outputContent');
        const presetBtns = document.querySelectorAll('.preset-btn');
        const speakBtn = document.getElementById('speakBtn');
        const voiceSelect = document.getElementById('voiceSelect');

        // Upload area click event
        uploadArea.addEventListener('click', () => {
            imageInput.click();
        });

        // Drag and drop functionality
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.style.background = '#d6eaf8';
            uploadArea.style.borderColor = '#2980b9';
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.style.background = '#ecf0f1';
            uploadArea.style.borderColor = '#3498db';
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.style.background = '#ecf0f1';
            uploadArea.style.borderColor = '#3498db';
            
            if (e.dataTransfer.files.length) {
                imageInput.files = e.dataTransfer.files;
                handleImageSelection();
            }
        });

        // Image selection handling
        imageInput.addEventListener('change', handleImageSelection);

        function handleImageSelection() {
            const file = imageInput.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    imagePreview.src = e.target.result;
                    imagePreview.style.display = 'block';
                    processBtn.disabled = false;
                    
                    // Update upload area text
                    uploadArea.querySelector('h3').textContent = 'Image Selected';
                    uploadArea.querySelector('p').textContent = 'Click to choose another';
                };
                reader.readAsDataURL(file);
            }
        }

        // Preset command buttons
        presetBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                textCommand.value = btn.getAttribute('data-command');
            });
        });

        // Process button click event
        processBtn.addEventListener('click', async () => {
            const file = imageInput.files[0];
            const command = textCommand.value.trim();
            
            if (!file) {
                alert('Please select an image first');
                return;
            }
            
            if (!command) {
                alert('Please enter a command');
                return;
            }

            // Show loading state
            loading.style.display = 'block';
            outputContent.innerHTML = '';
            processBtn.disabled = true;
            speakBtn.disabled = true;

            try {
                const formData = new FormData();
                formData.append('image', file);
                formData.append('text', command);

                const response = await fetch('/process', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                // Hide loading state
                loading.style.display = 'none';
                processBtn.disabled = false;

                if (result.error) {
                    outputContent.innerHTML = `
                        <div class="result-item error">
                            <div class="result-text">❌ Error: ${result.error}</div>
                        </div>
                    `;
                } else {
                    outputContent.innerHTML = `
                        <div class="result-item">
                            <div class="result-text">✅ ${result.prediction}</div>
                            <div class="timestamp">Processed at: ${new Date(result.timestamp).toLocaleString()}</div>
                        </div>
                    `;
                    speakBtn.disabled = false;
                }
            } catch (error) {
                loading.style.display = 'none';
                processBtn.disabled = false;
                outputContent.innerHTML = `
                    <div class="result-item error">
                        <div class="result-text">❌ Network Error: ${error.message}</div>
                    </div>
                `;
            }
        });

        // Text-to-speech functionality
        speakBtn.addEventListener('click', () => {
            const resultText = outputContent.querySelector('.result-text')?.textContent.replace('✅ ', '');
            if (resultText && 'speechSynthesis' in window) {
                const utterance = new SpeechSynthesisUtterance(resultText);
                utterance.lang = 'en-US';
                utterance.rate = 1.0;
                utterance.pitch = 1.0;
                
                // Get available voices
                const voices = speechSynthesis.getVoices();
                const englishVoice = voices.find(voice => 
                    voice.lang.includes('en')
                );
                if (englishVoice) {
                    utterance.voice = englishVoice;
                }
                
                speechSynthesis.speak(utterance);
            } else {
                alert('Your browser does not support text-to-speech functionality');
            }
        });

        // Initialize voice selection
        function populateVoiceList() {
            if ('speechSynthesis' in window) {
                const voices = speechSynthesis.getVoices();
                voiceSelect.innerHTML = '<option value="">Select Voice</option>';
                
                voices.forEach(voice => {
                    if (voice.lang.includes('en')) {
                        const option = document.createElement('option');
                        option.value = voice.name;
                        option.textContent = `${voice.name} (${voice.lang})`;
                        voiceSelect.appendChild(option);
                    }
                });
            }
        }

        // Voice list loading
        if ('speechSynthesis' in window) {
            speechSynthesis.onvoiceschanged = populateVoiceList;
            populateVoiceList();
        }

        // Voice selection change
        voiceSelect.addEventListener('change', () => {
            if (voiceSelect.value) {
                speakBtn.disabled = false;
            }
        });
    </script>
</body>
</html>
'''

# Route handlers
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/health', methods=['GET'])
def health_check():
    model_status = model is not None and tokenizer is not None
    return jsonify({
        "status": "healthy" if model_status else "degraded",
        "server": "sa2va_model_server",
        "model_loaded": model_status,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/info', methods=['GET'])
def server_info():
    return jsonify({
        "name": "Sa2VA Model Server",
        "version": "1.0",
        "endpoints": {
            "GET /": "Welcome page",
            "GET /health": "Health check", 
            "POST /process": "Process image and text",
            "GET /info": "Server information"
        }   
    })

@app.route('/process', methods=['POST'])
def process_data():
    try:
        # Check image file
        if 'image' not in request.files:
            return jsonify({"error": "Missing image file"}), 400

        image_file = request.files['image']
        text_command = request.form.get('text', 'Describe this image').strip()
        
        # Check model status
        if model is None or tokenizer is None:
            return jsonify({"error": "Model not properly loaded"}), 500
            
        # Check if file is empty (without consuming stream data)
        image_file.seek(0, 2)  # Move to end of file
        file_size = image_file.tell()  # Get file size
        image_file.seek(0)  # Reset to beginning of file
        
        if file_size == 0:
            return jsonify({"error": "Image file is empty"}), 400
        
        # Process inference
        result = process_image_and_text(image_file, text_command)
        if "error" in result:
            return jsonify(result), 500
            
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

if __name__ == '__main__':
    print("Sa2VA Model Server starting...")
    
    # Initialize model (only once)
    if not init_model():
        print("Model loading failed, exiting")
        exit(1)
        
    print("Server running at: http://0.0.0.0:8000")
    print("Press Ctrl+C to stop server")
    app.run(host='0.0.0.0', port=8000, debug=False)