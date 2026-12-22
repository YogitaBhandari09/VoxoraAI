CREATE TABLE IF NOT EXISTS enquiries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    guest_name TEXT NOT NULL,
    contact_number TEXT NOT NULL,
    email TEXT,
    check_in TEXT NOT NULL,
    check_out TEXT NOT NULL,
    adult_count INTEGER NOT NULL,
    child_count INTEGER NOT NULL,
    room_type TEXT NOT NULL,
    estimated_amount INTEGER,
    special_requests TEXT,
    status TEXT NOT NULL DEFAULT 'Pending - not a confirmed reservation'
);
