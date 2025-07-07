from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import os
import tempfile
from bihar_crime_analysis import EnhancedCrimeAnalyzer

app = Flask(__name__)

CORS(app, resources={r"/*": {"origins": "*"}})

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'excelFile' not in request.files or 'geojsonFile' not in request.files:
        return jsonify({'error': 'Both Excel and GeoJSON files are required'}), 400

    excel = request.files['excelFile']
    geojson = request.files['geojsonFile']

    # Create temporary files
    with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as excel_temp:
        excel.save(excel_temp.name)
        excel_path = excel_temp.name
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.geojson') as geojson_temp:
        geojson.save(geojson_temp.name)
        geojson_path = geojson_temp.name

    try:
        analyzer = EnhancedCrimeAnalyzer(excel_path, geojson_path)
        analyzer.generate_report()
        
        # Clean up temporary files
        try:
            os.unlink(excel_path)
            os.unlink(geojson_path)
        except:
            pass

        # Return the PDF directly to the browser
        return send_file(
            analyzer.get_pdf_buffer(),
            mimetype='application/pdf',
            as_attachment=False,  # Open in browser instead of downloading
            download_name='Crime_Report.pdf'
        )

    except Exception as e:
        # Clean up temporary files if they exist
        try:
            if 'excel_path' in locals(): os.unlink(excel_path)
            if 'geojson_path' in locals(): os.unlink(geojson_path)
        except:
            pass

        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
  

@app.route('/test')
def test():
    return jsonify({"message": "CORS working!"})
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5050, debug=True)
