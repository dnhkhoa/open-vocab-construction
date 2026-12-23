// CHỈ CẦN SỬA FILE NÀY KHI CÓ SERVER.
window.CONFIG = {
  API_BASE: location.protocol === 'file:' ? 'http://127.0.0.1:17080' : location.origin,                 // ví dụ 'http://127.0.0.1:17071' hoặc 'https://ten-mien-cua-ban'
  HEALTH: '/health',
  ANALYZE: '/analyze',
  TIMEOUT_MS: 60000,            // lần gọi đầu server còn phải nạp model
  HEADERS: {},                  // thêm header nếu server yêu cầu
  MAX_MB: 20,
  PROFILES: [                   // id gửi lên server
    { id: 'llmdet_ft_person', name: 'Accurate' },
    { id: 'yolo_adaptive', name: 'Fast' },
  ],
};
