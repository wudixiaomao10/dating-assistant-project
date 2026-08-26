-- 约会助手用户表（AUTH_BACKEND=mysql）
-- 用法：mysql -u root -p < scripts/init_mysql_users.sql

CREATE DATABASE IF NOT EXISTS dating_assistant
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE dating_assistant;

CREATE TABLE IF NOT EXISTS users (
  user_id       VARCHAR(64)  NOT NULL PRIMARY KEY COMMENT '用户 id，如 u_xxx',
  username      VARCHAR(32)  NOT NULL UNIQUE COMMENT '登录用户名',
  password_hash VARCHAR(255) NOT NULL COMMENT 'PBKDF2 密码哈希',
  created_at    VARCHAR(64)  NOT NULL COMMENT '注册时间 ISO8601',
  INDEX idx_users_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
