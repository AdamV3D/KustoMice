# Hand Dimensioner

A web-based application for extracting precise hand measurements from photos. Upload an image of your hand on A4 paper, and the system will automatically detect and measure key dimensions needed for custom mouse design.

## Features

- **Automatic Hand Detection**: Uses MediaPipe Hands for accurate landmark detection
- **Advanced Paper Detection**: Three-stage detection system:
  - ArUco marker detection (highest accuracy when marker is present)
  - Document scanner algorithm (primary method for automatic detection)
  - Edge-based detection (fallback method)
- **Precise Measurements**: Extracts finger lengths, palm width, and thumb dimensions
- **Left/Right Hand Recognition**: Automatically detects hand orientation
- **JSON Export**: Download measurements for use in 3D modeling software
- **Modern UI**: Responsive design that works on mobile and desktop

## Measurements Extracted

- **Index Finger**: Crease to tip, Web to tip
- **Middle Finger**: Crease to tip, Web to tip
- **Palm Width**: Across relaxed palm
- **Thumb**: Crease to tip, Knuckle to tip

## Overview

Hand Dimensioner is a full-stack web application that uses computer vision and machine learning to extract precise hand measurements from photographs. The system combines:

- **MediaPipe Hands**: For detecting 21 hand landmarks in real-time
- **OpenCV**: For computer vision operations and image processing
- **Document Scanner Library**: A vendored OpenCV-Document-Scanner fork for robust automatic paper corner detection
- **ArUco Marker Detection**: For high-accuracy paper detection when markers are present
- **Edge Detection**: Fallback method for paper detection using contour analysis
- **Perspective Correction**: For deskewing images to ensure accurate measurements
- **Measurement Calculation**: Converts pixel distances to millimeters using A4 paper as a reference scale

The application is designed for custom mouse design workflows, providing accurate finger lengths, palm width, and thumb dimensions that can be exported as JSON for use in 3D modeling software.

## Installation & Setup

### Prerequisites

Before starting, ensure you have the following installed:

- **Python 3.9 or higher** - Required for the backend API
- **Node.js 18 or higher** - Required for the frontend React application
- **npm** (comes with Node.js) - Package manager for frontend dependencies
- **pip** (comes with Python) - Package manager for Python dependencies

#### Installing Prerequisites

**On macOS:**

1. **Install Python:**
   - Option 1: Download from [python.org](https://www.python.org/downloads/)
   - Option 2: Using Homebrew: `brew install python3`
   - Verify: `python3 --version` (should show 3.9 or higher)

2. **Install Node.js:**
   - Option 1: Download from [nodejs.org](https://nodejs.org/)
   - Option 2: Using Homebrew: `brew install node`
   - Verify: `node --version` (should show v18 or higher)
   - Verify npm: `npm --version`

**On Windows:**

1. **Install Python:**
   - Download Python 3.9+ from [python.org](https://www.python.org/downloads/)
   - **Important**: Check "Add Python to PATH" during installation
   - Verify: Open Command Prompt or PowerShell and run `python --version` (should show 3.9 or higher)
   - If `python` doesn't work, try `py --version` or `python3 --version`

2. **Install Node.js:**
   - Download Node.js 18+ from [nodejs.org](https://nodejs.org/)
   - Run the installer and follow the setup wizard
   - Verify: Open Command Prompt or PowerShell and run `node --version` (should show v18 or higher)
   - Verify npm: `npm --version`

### Backend Setup

1. **Navigate to the backend directory:**
   ```bash
   cd backend
   ```

2. **Create a virtual environment:**
   
   **On macOS/Linux:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
   
   **On Windows (Command Prompt):**
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```
   
   **On Windows (PowerShell):**
   ```powershell
   python -m venv venv
   venv\Scripts\Activate.ps1
   ```
   
   > **Note for Windows PowerShell**: If you get an execution policy error, run:
   > ```powershell
   > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   > ```

3. **Upgrade pip (recommended):**
   ```bash
   pip install --upgrade pip
   ```

4. **Install backend dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   
   This will install:
   - FastAPI (web framework)
   - Uvicorn (ASGI server)
   - OpenCV (computer vision)
   - MediaPipe (hand detection)
   - NumPy (numerical computing)
   - Pydantic (data validation)
   - SciPy (scientific computing - required for document scanner)
   - Matplotlib (plotting - required for document scanner)
   - imutils (image utilities - required for document scanner)
   - ocrd-fork-pylsd (line segment detection - required for document scanner)
   - Pillow (image processing)
   - And other required packages
   
   > **Note**: Some dependencies (especially SciPy and NumPy) may take a few minutes to install, particularly on Windows. This is normal. If you encounter installation errors on Windows, ensure you have the latest version of pip and consider installing Microsoft Visual C++ Build Tools if needed.

5. **Run the backend server:**
   ```bash
   uvicorn app.main:app --reload
   ```
   
   The backend API will be available at `http://localhost:8000`
   
   > **Note**: Keep this terminal window open. The `--reload` flag enables auto-reload on code changes.

### Frontend Setup

1. **Open a new terminal window** (keep the backend running in the first terminal)

2. **Navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

3. **Install frontend dependencies:**
   ```bash
   npm install
   ```
   
   This will install:
   - React (UI framework)
   - Vite (build tool and dev server)
   - Axios (HTTP client)
   - And other required packages

4. **Run the development server:**
   ```bash
   npm run dev
   ```
   
   The frontend will be available at `http://localhost:5173`
   
   > **Note**: Keep this terminal window open as well.

### Starting the Application

To run Hand Dimensioner locally:

1. **Start the backend** (Terminal 1):
   ```bash
   cd backend
   source venv/bin/activate  # macOS/Linux
   # OR
   venv\Scripts\activate     # Windows
   
   uvicorn app.main:app --reload
   ```

2. **Start the frontend** (Terminal 2):
   ```bash
   cd frontend
   npm run dev
   ```

3. **Open your browser** and navigate to `http://localhost:5173`

   The frontend will automatically communicate with the backend API running on port 8000.

### Quick Setup Script (macOS/Linux)

If you're on macOS or Linux, you can use the provided setup script:

```bash
chmod +x setup.sh
./setup.sh
```

This script will:
- Check Python and Node.js versions
- Create a virtual environment
- Install all backend dependencies
- Install all frontend dependencies

After running the script, you'll still need to start both servers manually as described above.

## Usage

1. **Prepare Your Photo**:
   - Place your hand flat on an A4 sheet of paper
   - Ensure good lighting
   - Take photo straight from above
   - Make sure entire paper is visible
   - Keep hand relaxed with fingers slightly spread

2. **Paper Detection Methods**:
   The system uses a three-stage detection approach:
   - **ArUco Marker** (optional): Print an ArUco marker (6x6 dictionary) in the corner of the paper for highest accuracy
   - **Document Scanner** (primary): Automatic detection using advanced computer vision algorithms - works without markers
   - **Edge Detection** (fallback): Traditional contour-based detection if other methods fail
   
   No marker is required - the document scanner will automatically detect the paper in most cases!

3. **Upload and Analyze**:
   - Upload your photo using the web interface
   - Click "Analyze Hand" to process the image
   - Review the detected measurements
   - Adjust hand orientation if needed
   - Export measurements as JSON

## Project Structure

```
HandDimensioner/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── models.py            # Pydantic models
│   │   ├── services/
│   │   │   ├── paper_detector.py
│   │   │   ├── hand_detector.py
│   │   │   └── measurement_calculator.py
│   │   └── utils/
│   │       └── image_utils.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   ├── services/
│   │   └── utils/
│   └── package.json
└── README.md
```

## API Endpoints

### POST /api/analyze

Analyzes an uploaded hand image and returns measurements.

**Request**: Multipart form data with `file` field containing image

**Response**:
```json
{
  "success": true,
  "measurements": {
    "hand_orientation": "left",
    "index_finger": {
      "crease_to_tip_mm": 75.5,
      "web_to_tip_mm": 80.2
    },
    "middle_finger": {
      "crease_to_tip_mm": 82.3,
      "web_to_tip_mm": 87.1
    },
    "palm_width_mm": 95.4,
    "thumb_length_mm": 55.2,
    "thumb_knuckle_to_tip_mm": 60.1
  },
  "paper_detection_method": "edge_detection",
  "scale_factor_mm_per_pixel": 0.1234
}
```

## Technology Stack

- **Backend**: FastAPI, OpenCV, MediaPipe, NumPy, SciPy
- **Frontend**: React, Vite, Axios
- **Image Processing**: 
  - OpenCV for computer vision operations
  - OpenCV-Document-Scanner fork for automatic paper detection
  - MediaPipe for hand landmark detection
  - SciPy, Matplotlib, and imutils for document scanner support

## Accuracy

The system aims for ±1mm accuracy. Actual accuracy depends on:
- Image quality and lighting
- Camera angle (should be perpendicular to paper)
- Paper detection accuracy
- Hand landmark detection quality

## Future Enhancements

- Support for multiple paper sizes (US Letter, etc.)
- 3D model generation integration
- Batch processing of multiple images
- Measurement visualization overlay on image
- User account system for saving measurements

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]



