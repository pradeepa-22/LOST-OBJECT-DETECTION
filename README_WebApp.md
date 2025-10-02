# Object Detection Web Application

A web-based interface for your object detection project that allows users to upload a query image and video to find the last seen location of objects.

## Features

- 🖼️ **Image Upload**: Upload a query image of the object you want to find
- 🎥 **Video Processing**: Upload video files for object detection
- 🎯 **Real-time Detection**: Uses YOLOv5 and CLIP models for accurate object detection
- 📊 **Detailed Results**: Shows similarity scores, timestamps, and bounding boxes
- 📸 **Snapshot Generation**: Displays the last seen location with highlighted bounding box
- ⚙️ **Configurable Parameters**: Adjust detection sensitivity and processing options
- 📱 **Responsive Design**: Works on desktop and mobile devices

## Installation

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure YOLOv5 is Available**:
   Make sure your `yolov5` folder is in the project directory as it's required for the YOLO model.

3. **Verify Model Files**:
   Ensure `best.pt` is in the project root directory.

## Usage

1. **Start the Web Application**:
   ```bash
   python app.py
   ```

2. **Open Your Browser**:
   Navigate to `http://localhost:5000`

3. **Upload Files**:
   - Select a query image (the object you want to find)
   - Select a video file to process
   - Adjust detection parameters if needed
   - Click "Process Video"

4. **View Results**:
   - See the last seen location snapshot
   - View detailed statistics
   - Browse all matches found in the video

## Configuration Options

- **Frame Stride**: How many frames to skip between detections (1-10)
- **Similarity Threshold**: Minimum similarity score to consider a match (0-1)
- **Alpha**: Weight between CLIP and color features (0-1)
- **Target Classes**: Specific object classes to detect (comma-separated)

## File Structure

```
Object Detection/
├── app.py                 # Flask web application
├── main.py               # Original object detection script
├── best.pt               # Trained YOLO model
├── yolov5/               # YOLOv5 implementation
├── templates/
│   └── index.html        # Web interface
├── uploads/              # Temporary file storage
├── output/               # Generated results
├── requirements.txt      # Python dependencies
└── README_WebApp.md      # This file
```

## API Endpoints

- `GET /`: Main web interface
- `POST /upload`: Process uploaded files
- `GET /download/<filename>`: Download generated files

## Technical Details

- **Backend**: Flask web framework
- **AI Models**: YOLOv5 for object detection, CLIP for image similarity
- **Frontend**: HTML5, CSS3, JavaScript (vanilla)
- **File Support**: Images (JPG, PNG, JPEG), Videos (MP4, AVI, MOV)
- **Max File Size**: 100MB

## Troubleshooting

1. **Model Loading Issues**: Ensure `best.pt` exists and YOLOv5 folder is present
2. **Memory Issues**: Reduce frame stride or use smaller videos
3. **Slow Processing**: Consider using GPU by changing `DEVICE = select_device("0")` in app.py
4. **File Upload Errors**: Check file size limits and supported formats

## Performance Tips

- Use smaller videos for faster processing
- Increase frame stride for quicker results (less accurate)
- Use GPU if available for better performance
- Consider video compression before upload

## Security Notes

- Files are temporarily stored in `uploads/` directory
- Generated files are stored in `output/` directory
- Consider implementing file cleanup for production use
- Add authentication for production deployment
