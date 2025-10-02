import os
import sys
import time
import csv
import shutil
import base64
import subprocess
from datetime import datetime
 

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_ROOT, 'output')
UPLOAD_DIR = os.path.join(APP_ROOT, 'uploads')

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

DEFAULT_WEIGHTS = os.path.join(APP_ROOT, 'best.pt')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = UPLOAD_DIR
app.config['OUTPUT_FOLDER'] = OUTPUT_DIR

RUN_REGISTRY = {}


def run_main_with_inputs(weights_path: str, query_path: str, video_path: str) -> subprocess.CompletedProcess:

	cmd = [
		sys.executable,
		os.path.join(APP_ROOT, 'run_main_monkeypatch.py'),
		'--weights', weights_path,
		'--query', query_path,
		'--video', video_path,
	]
	return subprocess.run(cmd, capture_output=True, text=True, cwd=APP_ROOT)


def parse_match_log(csv_path: str):
	best_similarity = None
	last_seen_time = None
	total_matches = 0
	rows = []
	if not os.path.exists(csv_path):
		return best_similarity, last_seen_time, total_matches, rows

	with open(csv_path, newline='') as f:
		reader = csv.DictReader(f)
		for row in reader:
			rows.append(row)
			# final_sim is written as string with 4 decimals in main.py
			try:
				fs = float(row.get('final_sim', 'nan'))
			except Exception:
				fs = float('nan')
			try:
				time_sec = float(row.get('time_sec', 'nan'))
			except Exception:
				time_sec = float('nan')
			if fs == fs:  # not NaN
				if best_similarity is None or fs > best_similarity:
					best_similarity = fs
			if time_sec == time_sec:
				last_seen_time = time_sec
			total_matches += 1
	return best_similarity, last_seen_time, total_matches, rows


def _compute_color_cosine(img_bgr_a, img_bgr_b):
	import cv2
	import numpy as np
	hsv_a = cv2.cvtColor(img_bgr_a, cv2.COLOR_BGR2HSV)
	hsv_b = cv2.cvtColor(img_bgr_b, cv2.COLOR_BGR2HSV)
	hist_a = cv2.calcHist([hsv_a], [0,1,2], None, (32,32,32), [0,180,0,256,0,256])
	hist_b = cv2.calcHist([hsv_b], [0,1,2], None, (32,32,32), [0,180,0,256,0,256])
	hist_a = cv2.normalize(hist_a, hist_a).flatten()
	hist_b = cv2.normalize(hist_b, hist_b).flatten()
	return float(np.dot(hist_a, hist_b))


def _compute_orb_similarity(img_bgr_a, img_bgr_b):
	import cv2
	import numpy as np
	gray_a = cv2.cvtColor(img_bgr_a, cv2.COLOR_BGR2GRAY)
	gray_b = cv2.cvtColor(img_bgr_b, cv2.COLOR_BGR2GRAY)
	orb = cv2.ORB_create(nfeatures=1000)
	kp1, des1 = orb.detectAndCompute(gray_a, None)
	kp2, des2 = orb.detectAndCompute(gray_b, None)
	if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
		return 0.0
	bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
	matches = bf.match(des1, des2)
	if not matches:
		return 0.0
	matches = sorted(matches, key=lambda m: m.distance)
	# Normalize: more low-distance matches -> higher score
	# Take top 50 and map distance to score in [0,1]
	top = matches[:50]
	scores = [max(0.0, 1.0 - (m.distance/128.0)) for m in top]
	return float(sum(scores) / len(scores)) if scores else 0.0


def verify_presence(query_path: str, video_path: str, rows: list, best_similarity: float, threshold: float = 0.5):
	"""Return presence decision and verification metrics.

	- Finds the row with max final_sim
	- Extracts that frame and crops bbox
	- Compares cropped region vs query using color + ORB
	- Combines into verification_score and compares with threshold
	"""
	import cv2
	import numpy as np
	if not rows:
		return {
			'object_present': False,
			'verification_score': 0.0,
			'color_similarity_check': 0.0,
			'orb_similarity_check': 0.0,
			'used_threshold': threshold,
		}

	# best row by final_sim
	def _fs(r):
		try:
			return float(r.get('final_sim', 'nan'))
		except Exception:
			return float('nan')
	best_row = max(rows, key=_fs)

	cap = cv2.VideoCapture(video_path)
	frame_idx = int(float(best_row.get('frame_idx', '0')))
	cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
	ok, frame = cap.read()
	cap.release()
	if not ok or frame is None:
		return {
			'object_present': False,
			'verification_score': 0.0,
			'color_similarity_check': 0.0,
			'orb_similarity_check': 0.0,
			'used_threshold': threshold,
		}

	# crop bbox
	x1 = int(float(best_row.get('x1', '0')))
	y1 = int(float(best_row.get('y1', '0')))
	x2 = int(float(best_row.get('x2', '0')))
	y2 = int(float(best_row.get('y2', '0')))
	crop = frame[max(0,y1):max(0,y2), max(0,x1):max(0,x2)]
	query = cv2.imread(query_path)
	if crop is None or crop.size == 0 or query is None:
		return {
			'object_present': False,
			'verification_score': 0.0,
			'color_similarity_check': 0.0,
			'orb_similarity_check': 0.0,
			'used_threshold': threshold,
		}

	# resize crop roughly to query size for better ORB robustness
	hq, wq = query.shape[:2]
	if hq > 0 and wq > 0:
		crop = cv2.resize(crop, (wq, hq), interpolation=cv2.INTER_AREA)

	color_sim = _compute_color_cosine(query, crop)
	orb_sim = _compute_orb_similarity(query, crop)
	verification_score = 0.5 * color_sim + 0.5 * orb_sim
	object_present = (best_similarity is not None and best_similarity >= threshold) and (verification_score >= max(0.3, threshold*0.6))
	return {
		'object_present': bool(object_present),
		'verification_score': float(round(verification_score, 3)),
		'color_similarity_check': float(round(color_sim, 3)),
		'orb_similarity_check': float(round(orb_sim, 3)),
		'used_threshold': float(threshold),
	}

@app.route('/')
def index():
	return render_template('index_wrapper.html')


@app.route('/upload', methods=['POST'])
def upload_and_run():
	try:
		if 'query_image' not in request.files or 'video' not in request.files:
			return jsonify({'error': 'Both query image and video are required'}), 400

		query_file = request.files['query_image']
		video_file = request.files['video']
		weights_file = request.files.get('weights')

		if query_file.filename == '' or video_file.filename == '':
			return jsonify({'error': 'No files selected'}), 400

		# Save uploads
		ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
		query_name = f"query_{ts}_" + secure_filename(query_file.filename)
		video_name = f"video_{ts}_" + secure_filename(video_file.filename)
		query_path = os.path.join(UPLOAD_DIR, query_name)
		video_path = os.path.join(UPLOAD_DIR, video_name)
		query_file.save(query_path)
		video_file.save(video_path)

		weights_path = DEFAULT_WEIGHTS
		if weights_file and weights_file.filename:
			weights_name = f"weights_{ts}_" + secure_filename(weights_file.filename)
			weights_path = os.path.join(UPLOAD_DIR, weights_name)
			weights_file.save(weights_path)

		# Measure processing time
		start = time.time()
		proc = run_main_with_inputs(weights_path, query_path, video_path)
		end = time.time()
		processing_time_sec = round(end - start, 2)

		# Prepare outputs
		annotated_src = os.path.join(OUTPUT_DIR, 'annotated.mp4')
		best_img_src = os.path.join(OUTPUT_DIR, 'best_match.jpg')
		log_csv_src = os.path.join(OUTPUT_DIR, 'match_log.csv')

		# Copy outputs to unique names for download/viewing
		unique_prefix = f"run_{ts}"
		annotated_name = f"{unique_prefix}_annotated.mp4"
		best_img_name = f"{unique_prefix}_best.jpg"
		annotated_out = os.path.join(OUTPUT_DIR, annotated_name)
		best_img_out = os.path.join(OUTPUT_DIR, best_img_name)
		if os.path.exists(annotated_src):
			shutil.copyfile(annotated_src, annotated_out)
		if os.path.exists(best_img_src):
			shutil.copyfile(best_img_src, best_img_out)

		best_similarity, last_seen_time, total_matches, rows = parse_match_log(log_csv_src)

		# Encode images to base64 for inline display
		query_b64 = base64.b64encode(open(query_path, 'rb').read()).decode('utf-8') if os.path.exists(query_path) else None
		best_b64 = base64.b64encode(open(best_img_src, 'rb').read()).decode('utf-8') if os.path.exists(best_img_src) else None

		# Register this run for snapshot retrieval
		run_id = unique_prefix
		RUN_REGISTRY[run_id] = {
			'video_path': video_path,
			'rows': rows,
			'created_at': time.time()
		}

		# Verification: stricter presence decision
		verification_threshold = float(request.form.get('verification_threshold', 0.5))
		verification = verify_presence(query_path, video_path, rows, best_similarity, verification_threshold)

		# Collect stdout/stderr for debugging (optional)
		stdout_text = proc.stdout[-4000:] if proc.stdout else ''
		stderr_text = proc.stderr[-4000:] if proc.stderr else ''

		return jsonify({
			'success': proc.returncode == 0,
			'run_id': run_id,
			'processing_time_sec': processing_time_sec,
			'best_similarity': round(best_similarity, 3) if best_similarity is not None else None,
			'last_seen_time_sec': round(last_seen_time, 2) if last_seen_time is not None else None,
			'total_matches': total_matches,
			'log_rows': rows[:500],
			'query_image_b64': query_b64,
			'best_image_b64': best_b64,
			'annotated_video': annotated_name if os.path.exists(annotated_out) else None,
			'best_image': best_img_name if os.path.exists(best_img_out) else None,
			'object_present': verification['object_present'],
			'verification_score': verification['verification_score'],
			'color_similarity_check': verification['color_similarity_check'],
			'orb_similarity_check': verification['orb_similarity_check'],
			'verification_threshold': verification['used_threshold'],
			'stdout': stdout_text,
			'stderr': stderr_text,
		})

	except Exception as e:
		return jsonify({'error': str(e)}), 500


@app.route('/download/<path:filename>')
def download_file(filename):
	return send_from_directory(OUTPUT_DIR, filename)


@app.route('/snapshot/<run_id>')
def snapshot(run_id):
	try:
		idx = int(request.args.get('idx', '0'))
		info = RUN_REGISTRY.get(run_id)
		if not info:
			return ('Not Found', 404)
		rows = info.get('rows') or []
		if idx < 0 or idx >= len(rows):
			return ('Index out of range', 400)
		row = rows[idx]
		video_path = info['video_path']
		import cv2
		cap = cv2.VideoCapture(video_path)
		frame_idx = int(float(row.get('frame_idx', '0')))
		cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
		ok, frame = cap.read()
		cap.release()
		if not ok or frame is None:
			return ('Failed to read frame', 500)
		x1 = int(float(row.get('x1', '0')))
		y1 = int(float(row.get('y1', '0')))
		x2 = int(float(row.get('x2', '0')))
		y2 = int(float(row.get('y2', '0')))
		cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 3)
		label = f"{row.get('class_name','')} s:{row.get('final_sim','')} t:{row.get('time_sec','')}s"
		cv2.putText(frame, label, (x1, max(0, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,140,255), 2)
		_, buf = cv2.imencode('.jpg', frame)
		from flask import Response
		return Response(buf.tobytes(), mimetype='image/jpeg')
	except Exception as e:
		return (str(e), 500)

if __name__ == '__main__':
	app.run(host='0.0.0.0', port=5001, debug=True)


