# 阿里云 Ubuntu 单机部署指南

适用本仓库：`demos-travel-planner-agent1`（后端）+ `front`（前端）。

推荐架构：一台 ECS 同时跑 Nginx、Uvicorn、MySQL；Redis 可用本机或已有远程实例。

## 0. 云侧准备

1. 购买 Ubuntu 22.04 LTS ECS（建议 2核4G+）
2. 安全组放行：`22`、`80`、`443`（不要把 `8000` 对公网开放）
3. 解析域名（可选但推荐）
   - `www.example.com` → ECS 公网 IP（前端）
   - `api.example.com` → ECS 公网 IP（后端）
4. 本机用 SSH 登录：

```bash
ssh root@你的公网IP
```

## 1. 安装系统依赖

```bash
sudo apt update && sudo apt upgrade -y

# 先看 Ubuntu 版本（不同版本默认 Python 不同）
lsb_release -a
python3 --version

# 通用依赖（不要写死 python3.11；用系统自带 python3）
sudo apt install -y git nginx mysql-server python3 python3-venv python3-pip \
  build-essential curl

# 若必须要 3.11，再装 deadsnakes（可选）：
# sudo apt install -y software-properties-common
# sudo add-apt-repository -y ppa:deadsnakes/ppa
# sudo apt update
# sudo apt install -y python3.11 python3.11-venv

# Node.js 20
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs

# 可选：本机 Redis（若继续用远程 Redis 可跳过）
sudo apt install -y redis-server
```

> Ubuntu 22.04 默认多为 Python 3.10；24.04 多为 3.12。本项目用 **3.10+** 即可，不必强求 3.11。

## 2. 上传代码

任选其一：

```bash
# Git
sudo mkdir -p /opt/dating-assistant
sudo chown $USER:$USER /opt/dating-assistant
cd /opt/dating-assistant
git clone <你的仓库地址> .

# 或本机打包上传
# scp -r demos-travel-planner-agent1 front root@IP:/opt/dating-assistant/
```

最终目录建议：

```text
/opt/dating-assistant/
  demos-travel-planner-agent1/
  front/
  deploy/          # 本目录下的 systemd / nginx 样例
```

## 3. MySQL

```bash
sudo mysql
```

在 mysql 里执行：

```sql
CREATE DATABASE IF NOT EXISTS dating_assistant
  DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE USER IF NOT EXISTS 'dating'@'localhost' IDENTIFIED BY '换成强密码';
GRANT ALL PRIVILEGES ON dating_assistant.* TO 'dating'@'localhost';
FLUSH PRIVILEGES;
EXIT;
```

导入表结构：

```bash
cd /opt/dating-assistant/demos-travel-planner-agent1
sudo mysql dating_assistant < scripts/init_mysql_users.sql
# 若脚本里有 CREATE DATABASE / USE，也可：
# sudo mysql -u dating -p < scripts/init_mysql_users.sql
```

## 4. 后端环境

```bash
cd /opt/dating-assistant/demos-travel-planner-agent1
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install pymysql
```

编辑 `.env`（不要提交到 Git）：

```env
DASHSCOPE_API_KEY=你的key
TAVILY_API_KEY=你的key
AMAP_API_KEY=你的key

JWT_SECRET=请换成很长的随机字符串
JWT_EXPIRE_HOURS=168
AUTH_BACKEND=mysql
DATABASE_URL=mysql+pymysql://dating:换成强密码@127.0.0.1:3306/dating_assistant?charset=utf8mb4

REDIS_URL=redis://127.0.0.1:6379/0
# 若用远程 Redis：redis://IP:6379/0

DATE_CHECKPOINT_BACKEND=redis
MEMORY_ENABLED=true
```

先手动试跑：

```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
# Ctrl+C 停掉后改用 systemd
```

浏览器或本机：

```bash
curl http://127.0.0.1:8000/docs
```

## 5. systemd 托管后端

```bash
sudo cp /opt/dating-assistant/deploy/dating-assistant-api.service /etc/systemd/system/
# 按实际路径/用户改 service 文件中的 User、WorkingDirectory
sudo systemctl daemon-reload
sudo systemctl enable dating-assistant-api
sudo systemctl start dating-assistant-api
sudo systemctl status dating-assistant-api
```

看日志：

```bash
journalctl -u dating-assistant-api -f
```

## 6. 构建前端

```bash
cd /opt/dating-assistant/front
cat > .env.production <<'EOF'
VITE_API_BASE_URL=https://api.example.com
EOF
# 没有域名时临时可用：http://公网IP  （需把 API 也挂到同域反代，见下）

npm install
npm run build
sudo mkdir -p /var/www/dating-assistant
sudo rsync -a dist/ /var/www/dating-assistant/
```

## 7. Nginx

### 有域名（推荐）

```bash
sudo cp /opt/dating-assistant/deploy/nginx-web.conf /etc/nginx/sites-available/dating-web
sudo cp /opt/dating-assistant/deploy/nginx-api.conf /etc/nginx/sites-available/dating-api
# 修改配置里的 server_name、证书路径
sudo ln -sf /etc/nginx/sites-available/dating-web /etc/nginx/sites-enabled/
sudo ln -sf /etc/nginx/sites-available/dating-api /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```

申请 HTTPS：

```bash
sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d www.example.com -d api.example.com
```

### 无域名（公网 IP 临时演示）

用 `deploy/nginx-single-host.conf`：同机同端口，前端走 `/`，API 走 `/api/`。

注意：此时前端 `.env.production` 应设为：

```env
VITE_API_BASE_URL=
```

或：

```env
VITE_API_BASE_URL=http://你的公网IP
```

然后重新 `npm run build` 并同步到 `/var/www/dating-assistant`。

## 8. 生产 CORS

把 `api/main.py` 中：

```python
allow_origins=["*"]
```

改为你的前端域名，例如：

```python
allow_origins=["https://www.example.com"]
```

改完后：

```bash
sudo systemctl restart dating-assistant-api
```

## 9. 验收

1. 打开 `https://www.example.com`（或 `http://公网IP`）
2. 注册账号 → MySQL 中应有记录：
   ```sql
   SELECT user_id, username, created_at FROM dating_assistant.users;
   ```
3. 新建约会 / 情感咨询，流式输出正常
4. 侧边栏「我的记忆」可刷新

## 10. 常用运维

```bash
# 更新代码后
cd /opt/dating-assistant/demos-travel-planner-agent1
source .venv/bin/activate
pip install -r requirements.txt
sudo systemctl restart dating-assistant-api

cd /opt/dating-assistant/front
npm install && npm run build
sudo rsync -a dist/ /var/www/dating-assistant/
```

## 排错

| 现象 | 排查 |
|------|------|
| 注册一直「处理中」 | `systemctl status dating-assistant-api`；MySQL 密码 / `DATABASE_URL` |
| 前端调不通 API | `.env.production` 的 `VITE_API_BASE_URL`；安全组；Nginx `proxy_pass` |
| SSE 不流式 | Nginx 是否 `proxy_buffering off` |
| 502 | 后端是否只监听 `127.0.0.1:8000`；`journalctl -u dating-assistant-api` |
| CORS 报错 | `allow_origins` 是否含前端真实域名 |
