import { defineRailway, project, service } from "railway/iac";
// This repository manages only its own resources in the environment. Other
// repositories export their own partial name.
// See https://docs.railway.com/infrastructure-as-code#multi-repo-projects
export const partial = "lungcare-ai";
export default defineRailway(() => {
  const lungcareAi = service("lungcare-ai", {
    build: { buildEnvironment: "V3", builder: "NIXPACKS" },
    start: "uvicorn app:app --host 0.0.0.0 --port $PORT",
    healthcheck: "/",
    healthcheckTimeout: 300,
    replicas: { "ams": 1 },
  });

  return project("lungcare-ai", {
    variables: { managed: false },
    resources: [lungcareAi],
  });
});
