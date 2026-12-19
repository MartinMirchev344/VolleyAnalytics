import type { RouteObject } from "react-router";

import { Layout } from "./components/Layout";
import { BoxScorePage } from "./pages/BoxScorePage";
import { ErrorPage } from "./pages/ErrorPage";
import { MatchesPage } from "./pages/MatchesPage";
import { MatchPage } from "./pages/MatchPage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { ReviewPage } from "./pages/ReviewPage";

export const routes: RouteObject[] = [
  {
    path: "/",
    element: <Layout />,
    errorElement: <ErrorPage />,
    children: [
      { index: true, element: <MatchesPage /> },
      {
        path: "matches/:matchId",
        element: <MatchPage />,
        errorElement: <ErrorPage />,
        children: [
          { index: true, element: <BoxScorePage /> },
          { path: "review", element: <ReviewPage /> },
        ],
      },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
];
