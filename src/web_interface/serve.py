"""
Basit HTTP sunucu - CSP olmadan
"""
from http.server import HTTPServer, SimpleHTTPRequestHandler
import sys

class NoCacheHTTPRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # CSP header'ı ekleme
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()

if __name__ == '__main__':
    port = 8080
    server = HTTPServer(('localhost', port), NoCacheHTTPRequestHandler)
    print(f'Web sunucusu http://localhost:{port} adresinde calisiyor...')
    print('Durdurmak icin Ctrl+C')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nSunucu durduruldu.')
        sys.exit(0)
