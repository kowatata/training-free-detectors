from demo.demo import app

if __name__ == "__main__":
    # 默认仅在本地启动演示。
    app.launch(show_api=False, debug=True, share=False)
