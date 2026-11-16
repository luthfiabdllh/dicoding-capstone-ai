-- Dijalankan sekali oleh admin database, sebelum migrasi pertama layanan AI.
-- Role layanan chatbot hanya berhak atas skema `chatbot` (kontrak-chatbot.md 5.5);
-- tabel Nest di skema `public` tidak diberi GRANT apa pun ke role ini.
--
--   psql "$ADMIN_DATABASE_URL" -v password="'<kata-sandi-kuat>'" -f deploy/postgres-role.sql

CREATE ROLE tumbass_chatbot LOGIN PASSWORD :password;
CREATE SCHEMA IF NOT EXISTS chatbot AUTHORIZATION tumbass_chatbot;
ALTER ROLE tumbass_chatbot SET search_path = chatbot;
-- Catatan: di Postgres < 15 semua role boleh CREATE di skema public. Cabut hak itu
-- hanya bila role Nest adalah pemilik skema public, agar migrasi Nest tidak terganggu.
