export async function api(path, body) {
  const res = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (
    !res.ok &&
    (path.startsWith("jobs") ||
      path.startsWith("services") ||
      path.startsWith("replay") ||
      path.startsWith("dataset/"))
  )
    throw Error(
      (await res.json().catch(() => ({}))).error ||
        "无法提交任务，请核对节点和数据范围",
    );
  if (!res.ok)
    throw Error(
      {
        409: "样本内容或审核状态已变化，请刷新后重新选择",
        422: "模型、层号、精度或隐藏维度不一致，请分开创建",
        404: "未找到文件，请刷新",
      }[res.status] || "请求失败，请检查服务和数据",
    );
  return res.json();
}
